import * as THREE from 'three';
import {ColladaLoader} from 'three/addons/loaders/ColladaLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const container = document.getElementById('cbf-robot-view');
const status = document.getElementById('cbf-robot-status');
const xyz = text => (text || '0 0 0').trim().split(/\s+/).map(Number);
let pending = null;
let updatePose = null;
window.addEventListener('cbf-pose', event => {
  pending = event.detail;
  if (updatePose) updatePose(pending);
});

function setOrigin(group, element) {
  if (!element) return;
  group.position.fromArray(xyz(element.getAttribute('xyz')));
  group.rotation.set(...xyz(element.getAttribute('rpy')), 'ZYX');
}

async function initialize() {
  const response = await fetch('/robot-model/urdf/go2_description.urdf');
  if (!response.ok) throw Error('Could not load the Go2 URDF');
  const xml = new DOMParser().parseFromString(await response.text(), 'application/xml');
  if (xml.querySelector('parsererror')) throw Error('Invalid Go2 URDF');
  const links = [...xml.querySelectorAll('robot > link')];
  const filenames = [...new Set(links.map(link => link.querySelector('visual mesh')?.getAttribute('filename')?.split('/').pop()).filter(Boolean))];
  const loader = new ColladaLoader();
  const meshes = new Map(await Promise.all(filenames.map(async name => {
    const model = await loader.loadAsync('/robot-model/dae/' + encodeURIComponent(name));
    model.scene.rotation.set(0, 0, 0);
    return [name, model.scene];
  })));
  const groups = new Map();
  for (const link of links) {
    const group = new THREE.Group();
    const visual = link.querySelector('visual');
    const name = visual?.querySelector('mesh')?.getAttribute('filename')?.split('/').pop();
    if (name && meshes.has(name)) {
      const geometry = new THREE.Group();
      setOrigin(geometry, visual.querySelector('origin'));
      geometry.add(meshes.get(name).clone(true));
      group.add(geometry);
    }
    groups.set(link.getAttribute('name'), group);
  }
  const joints = new Map();
  for (const joint of xml.querySelectorAll('robot > joint')) {
    const parent = groups.get(joint.querySelector('parent')?.getAttribute('link'));
    const child = groups.get(joint.querySelector('child')?.getAttribute('link'));
    if (!parent || !child) continue;
    const placement = new THREE.Group(), rotation = new THREE.Group();
    setOrigin(placement, joint.querySelector('origin'));
    placement.add(rotation); rotation.add(child); parent.add(placement);
    if (joint.getAttribute('type') !== 'fixed') {
      joints.set(joint.getAttribute('name'), {rotation,
        axis: new THREE.Vector3(...xyz(joint.querySelector('axis')?.getAttribute('xyz'))).normalize()});
    }
  }
  const root = groups.get('base_link');
  if (!root) throw Error('URDF has no base_link');
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#151d2a');
  scene.add(new THREE.AmbientLight(0xffffff, 1.7));
  const light = new THREE.DirectionalLight(0xffffff, 2.2);
  light.position.set(2, 4, 3); scene.add(light);
  // Keep the robot centered while translating the repeated grid in world coordinates.
  const gridSpacing = 0.1;
  const grid = new THREE.GridHelper(10, 100, '#2d3b4d', '#2d3b4d');
  scene.add(grid);
  const pivot = new THREE.Group(), rosFrame = new THREE.Group();
  rosFrame.rotation.x = -Math.PI / 2; rosFrame.add(root); pivot.add(rosFrame); scene.add(pivot);
  // CBF records contain 2D points, so box dimensions are display markers only.
  const obstacles = new THREE.Group();
  obstacles.rotation.x = -Math.PI / 2;
  scene.add(obstacles);
  // Draw the body-fixed coverage and safety circles on the world ground.
  const footprintFrame = new THREE.Group(), footprintYaw = new THREE.Group();
  footprintFrame.rotation.x = -Math.PI / 2;
  footprintFrame.add(footprintYaw); scene.add(footprintFrame);
  const ringPoints = Array.from({length: 65}, (_, index) => {
    const angle = index * 2 * Math.PI / 64;
    return new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0);
  });
  const ringGeometry = new THREE.BufferGeometry().setFromPoints(ringPoints);
  const coverageMaterial = new THREE.LineBasicMaterial({color: 0xffd05b});
  const safetyMaterial = new THREE.LineBasicMaterial({color: 0xff6b6b});
  const footprintRings = Array.from({length: 8}, () => {
    const coverage = new THREE.Line(ringGeometry, coverageMaterial);
    const safety = new THREE.Line(ringGeometry, safetyMaterial);
    footprintYaw.add(coverage, safety);
    return {coverage, safety};
  });
  const boxGeometry = new THREE.BoxGeometry(0.06, 0.06, 0.18);
  const candidateMaterial = new THREE.MeshStandardMaterial({color: 0x94a3b8});
  const selectedMaterial = new THREE.MeshStandardMaterial({color: 0xff9f43});
  const memoryMaterial = new THREE.MeshStandardMaterial({color: 0x9a6adb});
  const selectedMemoryMaterial = new THREE.MeshStandardMaterial({color: 0xe34ee4});
  const representedMemoryMaterial = new THREE.MeshStandardMaterial({color: 0x339fdb});
  let candidateBoxes = null, selectedBoxes = null, memoryBoxes = null, selectedMemoryBoxes = null, representedMemoryBoxes = null;
  const transform = new THREE.Object3D();
  function updateBoxes(mesh, points, material, robot) {
    if (!mesh || mesh.userData.capacity < points.length) {
      if (mesh) { obstacles.remove(mesh); mesh.dispose(); }
      mesh = new THREE.InstancedMesh(boxGeometry, material, Math.max(points.length, 1));
      mesh.userData.capacity = Math.max(points.length, 1);
      obstacles.add(mesh);
    }
    mesh.count = 0;
    for (const point of points) {
      const x = Array.isArray(point) ? point[0] : point.x;
      const y = Array.isArray(point) ? point[1] : point.y;
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      transform.position.set(x - robot[0], y - robot[1], 0.09);
      transform.updateMatrix();
      mesh.setMatrixAt(mesh.count++, transform.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    return mesh;
  }
  const renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 20);
  camera.position.set(0.9, 0.65, 0.85);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.25, 0); controls.update();
  const render = () => renderer.render(scene, camera);
  controls.addEventListener('change', render);
  const resize = () => {
    const width = container.clientWidth || 1, height = container.clientHeight || 1;
    renderer.setSize(width, height); camera.aspect = width / height; camera.updateProjectionMatrix(); render();
  };
  new ResizeObserver(resize).observe(container);
  const bounds = new THREE.Box3();
  updatePose = frame => {
    footprintYaw.rotation.z = Number.isFinite(frame.robot?.[2]) ? frame.robot[2] : 0;
    footprintRings.forEach(({coverage, safety}, index) => {
      const point = frame.formulation === 'footprint' ? frame.footprint?.[index] : null;
      const visible = point && [point.x, point.y, point.radius, frame.margin].every(Number.isFinite);
      coverage.visible = safety.visible = Boolean(visible);
      if (!visible) return;
      coverage.position.set(point.x, point.y, 0.012);
      safety.position.set(point.x, point.y, 0.013);
      coverage.scale.setScalar(point.radius);
      safety.scale.setScalar(point.radius + frame.margin);
    });
    if (frame.robot && Number.isFinite(frame.robot[0]) && Number.isFinite(frame.robot[1])) {
      grid.position.x = -((frame.robot[0] % gridSpacing) + gridSpacing) % gridSpacing;
      // ROS +y maps to Three.js -z under the frame rotation below.
      grid.position.z = ((frame.robot[1] % gridSpacing) + gridSpacing) % gridSpacing;
      candidateBoxes = updateBoxes(candidateBoxes, frame.candidates || [], candidateMaterial, frame.robot);
      selectedBoxes = updateBoxes(selectedBoxes, frame.selected || [], selectedMaterial, frame.robot);
      const memory = frame.memory?.cells || [];
      memoryBoxes = updateBoxes(memoryBoxes, memory.filter(point => !point.selected && !point.represented_by_existing), memoryMaterial, frame.robot);
      selectedMemoryBoxes = updateBoxes(selectedMemoryBoxes, memory.filter(point => point.selected), selectedMemoryMaterial, frame.robot);
      representedMemoryBoxes = updateBoxes(representedMemoryBoxes, memory.filter(point => point.represented_by_existing), representedMemoryMaterial, frame.robot);
    } else {
      if (candidateBoxes) candidateBoxes.count = 0;
      if (selectedBoxes) selectedBoxes.count = 0;
      if (memoryBoxes) memoryBoxes.count = 0;
      if (selectedMemoryBoxes) selectedMemoryBoxes.count = 0;
      if (representedMemoryBoxes) representedMemoryBoxes.count = 0;
    }
    const sample = frame.joints;
    // Never display the previous sample as if it were the selected cycle's pose.
    root.visible = Boolean(sample?.fresh);
    if (sample?.fresh) {
      for (const [name, joint] of joints) {
        const angle = sample.positions[name];
        joint.rotation.quaternion.setFromAxisAngle(joint.axis, Number.isFinite(angle) ? angle : 0);
      }
      root.rotation.z = Number.isFinite(frame.robot[2]) ? frame.robot[2] : 0;
      pivot.position.y = 0; pivot.updateWorldMatrix(true, true);
      bounds.setFromObject(pivot);
      if (!bounds.isEmpty()) pivot.position.y = -bounds.min.y;
      const missing = [...joints.keys()].filter(name => !Number.isFinite(sample.positions[name]));
      status.textContent = `Joint sample age ${(sample.age * 1000).toFixed(0)} ms. Yaw from CBF; roll and pitch unavailable.` +
        (missing.length ? ` Missing joints: ${missing.join(', ')}` : ' Drag to rotate; scroll to zoom.');
    } else {
      status.textContent = sample?.age == null ? 'No recorded joint state at this cycle.' :
        `Joint state is stale (${(sample.age * 1000).toFixed(0)} ms); robot hidden.`;
    }
    render();
  };
  resize();
  if (pending) updatePose(pending);
}
initialize().catch(error => {status.textContent = 'Robot view unavailable: ' + error.message;});
