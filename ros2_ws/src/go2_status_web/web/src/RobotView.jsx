import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as THREE from 'three';

const initialCamera = [0.9, 0.65, 0.85];
const cameraTarget = [0, 0.26, 0];
const gridSpacing = 0.1;

function GroundGrid({position}) {
  const origin = useRef(null);
  const lastOffset = useRef([0, 0]);
  if (position?.length >= 2 && Number.isFinite(position[0]) && Number.isFinite(position[1])) {
    if (!origin.current) origin.current = [position[0], position[1]];
    // ROS +Y maps to Three -Z. Shift the world opposite robot translation.
    lastOffset.current = [origin.current[0] - position[0], position[1] - origin.current[1]];
  }
  const [x, z] = lastOffset.current;
  // The grid repeats every cell, so keep it centered as odometry grows.
  return <gridHelper args={[2, 20, '#2d3b4d', '#2d3b4d']} position={[x % gridSpacing, 0, z % gridSpacing]} />;
}

function xyz(text) {
  return (text || '0 0 0').trim().split(/\s+/).map(Number);
}

function origin(group, element) {
  if (!element) return;
  group.position.fromArray(xyz(element.getAttribute('xyz')));
  group.rotation.set(...xyz(element.getAttribute('rpy')), 'ZYX');
}

async function loadRobot() {
  const response = await fetch('/model/urdf/go2_description.urdf');
  if (!response.ok) throw new Error(`Robot model request failed (${response.status})`);
  const xml = new DOMParser().parseFromString(await response.text(), 'application/xml');
  if (xml.querySelector('parsererror')) throw new Error('Robot model XML is invalid');

  const links = [...xml.querySelectorAll('robot > link')];
  const meshNames = [...new Set(links.map(link => link.querySelector('visual mesh')?.getAttribute('filename')?.split('/').pop()).filter(Boolean))];
  const loader = new ColladaLoader();
  const meshes = new Map(await Promise.all(meshNames.map(async name => {
    const model = await loader.loadAsync(`/model/dae/${name}`);
    // The URDF and COLLADA vertices both use ROS Z-up coordinates.
    model.scene.rotation.set(0, 0, 0);
    return [name, model.scene];
  })));

  const linkGroups = new Map();
  for (const link of links) {
    const group = new THREE.Group();
    group.name = link.getAttribute('name');
    const visual = link.querySelector('visual');
    const meshName = visual?.querySelector('mesh')?.getAttribute('filename')?.split('/').pop();
    if (meshName && meshes.has(meshName)) {
      const visualGroup = new THREE.Group();
      origin(visualGroup, visual.querySelector('origin'));
      visualGroup.add(meshes.get(meshName).clone(true));
      group.add(visualGroup);
    }
    linkGroups.set(group.name, group);
  }

  const joints = new Map();
  for (const joint of xml.querySelectorAll('robot > joint')) {
    const parent = linkGroups.get(joint.querySelector('parent')?.getAttribute('link'));
    const child = linkGroups.get(joint.querySelector('child')?.getAttribute('link'));
    if (!parent || !child) continue;
    const placement = new THREE.Group();
    origin(placement, joint.querySelector('origin'));
    const rotation = new THREE.Group();
    placement.add(rotation);
    rotation.add(child);
    parent.add(placement);
    if (joint.getAttribute('type') !== 'fixed') {
      const axis = new THREE.Vector3(...xyz(joint.querySelector('axis')?.getAttribute('xyz'))).normalize();
      joints.set(joint.getAttribute('name'), {rotation, axis});
    }
  }
  return {root: linkGroups.get('base_link'), joints};
}

function CameraControls({reset}) {
  const {camera, gl, invalidate} = useThree();
  useEffect(() => {
    const controls = new OrbitControls(camera, gl.domElement);
    controls.target.set(...cameraTarget);
    controls.enablePan = false;
    controls.minDistance = 0.45;
    controls.maxDistance = 3;
    controls.addEventListener('change', invalidate);
    controls.update();
    return () => {
      controls.removeEventListener('change', invalidate);
      controls.dispose();
    };
  }, [camera, gl, invalidate]);
  useEffect(() => {
    camera.position.set(...initialCamera);
    camera.lookAt(...cameraTarget);
    invalidate();
  }, [camera, reset, invalidate]);
  return null;
}

function Robot({model, jointPositions, orientation}) {
  const invalidate = useThree(state => state.invalidate);
  const poseGroup = useRef(null);
  const bounds = useRef(new THREE.Box3());
  useLayoutEffect(() => {
    for (const [name, joint] of model.joints) {
      const angle = jointPositions?.find(item => item.name === name)?.position;
      if (Number.isFinite(angle)) joint.rotation.quaternion.setFromAxisAngle(joint.axis, angle);
    }
    if (orientation?.length === 4 && orientation.every(Number.isFinite)) {
      const [w, x, y, z] = orientation;
      const quaternion = new THREE.Quaternion(x, y, z, w).normalize();
      model.root.quaternion.copy(quaternion);
    }
    // Box3 uses each mesh's cached geometry bounds; only the link transforms
    // change as joint positions arrive. Keep the lowest visible point at y=0.
    poseGroup.current.position.y = 0;
    poseGroup.current.updateWorldMatrix(true, true);
    bounds.current.setFromObject(poseGroup.current);
    if (!bounds.current.isEmpty()) poseGroup.current.position.y = -bounds.current.min.y;
    invalidate();
  }, [model, jointPositions, orientation, invalidate]);
  return <group ref={poseGroup} rotation={[-Math.PI / 2, 0, 0]}><primitive object={model.root} /></group>;
}

export default function RobotView({joints, imu, odom, fresh}) {
  const [model, setModel] = useState(null);
  const [error, setError] = useState('');
  const [reset, setReset] = useState(0);
  useEffect(() => {
    let cancelled = false;
    loadRobot().then(value => { if (!cancelled) setModel(value); })
      .catch(reason => { if (!cancelled) setError(reason.message); });
    return () => { cancelled = true; };
  }, []);

  return <section className="robot-view">
    <div className="robot-view-heading"><div><div className="label">Robot pose</div><h2>3D view</h2></div><button className="secondary" onClick={() => setReset(value => value + 1)}>Reset view</button></div>
    <div className="robot-canvas">
      <Canvas frameloop="demand" dpr={1} camera={{position: initialCamera, fov: 42, near: 0.01, far: 20}}>
        <color attach="background" args={['#151d2a']} />
        <ambientLight intensity={1.7} />
        <directionalLight position={[2, 4, 3]} intensity={2.2} />
        <GroundGrid position={odom?.position} />
        <axesHelper args={[0.22]} position={[-0.55, 0.01, -0.55]} />
        {model && <Robot model={model} jointPositions={joints} orientation={imu?.orientation} />}
        <CameraControls reset={reset} />
      </Canvas>
      {(!model || !fresh) && <div className="robot-view-state">{error || (!model ? 'Loading robot model…' : 'Pose data stale')}</div>}
    </div>
    <p className="small">Drag to rotate · Scroll or pinch to zoom</p>
  </section>;
}
