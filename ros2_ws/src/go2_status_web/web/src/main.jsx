import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';
import RobotView from './RobotView.jsx';

const WS = `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}`;
const postureNames = ['Laid down', 'Standing', 'Standing up', 'Laying down', 'Stand holding'];
const modeNames = ['Controller', 'Navigation'];
const value = (data, key) => data[key]?.value;
const age = (data, key) => data[key] ? (Date.now() / 1000 - data[key].received_at) : Infinity;
const number = (v, n = 2) => Number.isFinite(v) ? v.toFixed(n) : '—';
const degrees = radians => radians * 180 / Math.PI;

function TouchStick({label, onMove}) {
  const [position, setPosition] = useState({x: 0, y: 0});
  const activePointer = useRef(null);
  function move(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const radius = bounds.width / 2;
    const x = Math.max(-1, Math.min(1, (event.clientX - bounds.left - radius) / radius));
    const y = Math.max(-1, Math.min(1, (event.clientY - bounds.top - radius) / radius));
    setPosition({x, y});
    onMove(x, y);
  }
  function release(event) {
    if (activePointer.current !== event.pointerId) return;
    activePointer.current = null;
    setPosition({x: 0, y: 0});
    onMove(0, 0);
  }
  return <div className="touch-stick-wrap"><div className="touch-stick" role="group" aria-label={label}
    onPointerDown={event => { activePointer.current = event.pointerId; event.currentTarget.setPointerCapture(event.pointerId); move(event); }}
    onPointerMove={event => { if (activePointer.current === event.pointerId) move(event); }}
    onPointerUp={release} onPointerCancel={release} onLostPointerCapture={release}>
    <div className="touch-stick-thumb" style={{transform: `translate(${position.x * 92}%, ${position.y * 92}%)`}} />
  </div><span>{label}</span></div>;
}

function JointPosition({joint}) {
  const angle = degrees(joint.position);
  const width = Number.isFinite(angle) ? `${Math.min(Math.abs(angle), 180) / 3.6}%` : '0%';
  return <div className="joint-position">
    <span className="joint-name">{joint.name}</span>
    <div className="joint-track" role="img" aria-label={`${joint.name}: ${number(angle, 1)} degrees`}>
      <div className="joint-zero" />
      <div className={`joint-fill ${angle < 0 ? 'negative' : 'positive'}`} style={{width}} />
    </div>
    <strong>{number(angle, 1)}°</strong>
  </div>;
}

function App() {
  const [authorized, setAuthorized] = useState(false);
  const [token, setToken] = useState('');
  const [message, setMessage] = useState('');
  const [postureMessage, setPostureMessage] = useState('');
  const [controlMessage, setControlMessage] = useState('');
  const [data, setData] = useState({});
  const [connected, setConnected] = useState(false);
  const [tab, setTab] = useState('Status');
  const [gamepad, setGamepad] = useState('Waiting for controller');
  const [axes, setAxes] = useState([0, 0, 0, 0]);
  const [control, setControl] = useState(false);
  const [wantControl, setWantControl] = useState(false);
  const [controlSource, setControlSource] = useState('gamepad');
  const [phoneLandscape, setPhoneLandscape] = useState(false);
  const [busy, setBusy] = useState(false);
  const gamepadSocket = useRef(null);
  const phoneAxes = useRef([0, 0, 0, 0]);
  const modeRef = useRef(null);
  const modePending = useRef(false);
  const previousA = useRef(false);
  modeRef.current = age(data, 'mode') < 1 ? value(data, 'mode') : null;

  function requestModeSwitch() {
    const socket = gamepadSocket.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || modePending.current || ![0, 1].includes(modeRef.current)) {
      setControlMessage('Cannot switch mode: no fresh mode or request pending');
      return;
    }
    modePending.current = true;
    socket.send(JSON.stringify({type: 'set_mode', mode: modeRef.current === 0 ? 1 : 0}));
  }

  useEffect(() => {
    const query = window.matchMedia('(orientation: landscape)');
    const update = () => setPhoneLandscape(query.matches);
    update();
    query.addEventListener('change', update);
    return () => query.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    if (controlSource === 'phone' && (tab !== 'Phone control' || !phoneLandscape)) {
      phoneAxes.current = [0, 0, 0, 0];
      setWantControl(false);
    }
  }, [tab, phoneLandscape, controlSource]);

  useEffect(() => {
    fetch('/api/status').then(r => { if (r.ok) setAuthorized(true); }).catch(() => {});
  }, []);

  useEffect(() => {
    if (!authorized) return;
    const detect = () => {
      if (!navigator.getGamepads) {
        setGamepad('Gamepad API unavailable in this browser or page context');
        return;
      }
      let pads;
      try { pads = [...navigator.getGamepads()]; }
      catch (error) { setGamepad(`Gamepad API blocked: ${error.message}`); return; }
      const pad = pads.find(p => p?.connected);
      if (!pad) {
        setGamepad(`No gamepad detected (${pads.filter(Boolean).length} browser slots; ${window.isSecureContext ? 'secure' : 'insecure'} page; ${document.hasFocus() ? 'focused' : 'unfocused'}). Focus this tab and press a gamepad button.`);
        setAxes([0, 0, 0, 0]);
      } else if (pad.mapping !== 'standard' || pad.axes.length < 4 || pad.buttons.length < 6) {
        setGamepad(`Unsupported gamepad mapping: ${pad.id}`);
      } else {
        setGamepad(pad.id);
        setAxes(pad.axes.slice(0, 4));
      }
    };
    detect();
    const timer = setInterval(detect, 250);
    window.addEventListener('gamepadconnected', detect);
    window.addEventListener('gamepaddisconnected', detect);
    return () => { clearInterval(timer); window.removeEventListener('gamepadconnected', detect); window.removeEventListener('gamepaddisconnected', detect); };
  }, [authorized]);

  useEffect(() => {
    if (!authorized) return;
    let stopped = false, statusWs, statusRetry;
    function openStatus() {
      if (stopped) return;
      statusWs = new WebSocket(`${WS}/ws/status`);
      statusWs.onopen = () => setConnected(true);
      statusWs.onmessage = event => setData(JSON.parse(event.data));
      statusWs.onclose = () => { setConnected(false); if (!stopped) statusRetry = setTimeout(openStatus, 1000); };
    }
    openStatus();
    return () => { stopped = true; clearTimeout(statusRetry); statusWs?.close(); };
  }, [authorized]);

  useEffect(() => {
    if (!authorized || !wantControl) return;
    let stopped = false, padWs, padRetry;
    function openPad() {
      if (stopped) return;
      padWs = new WebSocket(`${WS}/ws/gamepad`);
      gamepadSocket.current = padWs;
      padWs.onmessage = event => {
        const reply = JSON.parse(event.data);
        if (reply.type === 'mode_result') {
          modePending.current = false;
          setControlMessage(reply.message || (reply.success ? 'Mode changed' : 'Mode request failed'));
          return;
        }
        setControl(Boolean(reply.accepted));
        setControlMessage(reply.accepted ? 'Control lease active' : reply.reason || 'Control request rejected');
        if (!reply.accepted) setWantControl(false);
      };
      padWs.onclose = () => { modePending.current = false; previousA.current = false; setControl(false); if (!stopped) { setControlMessage('Gamepad connection closed; retrying'); padRetry = setTimeout(openPad, 1000); } };
    }
    openPad();
    return () => { stopped = true; clearTimeout(padRetry); padWs?.close(); gamepadSocket.current = null; setControl(false); };
  }, [authorized, wantControl]);

  useEffect(() => {
    if (!authorized || !control) return;
    const timer = setInterval(() => {
      const socket = gamepadSocket.current;
      if (!socket || socket.readyState !== WebSocket.OPEN) return;
      if (controlSource === 'phone') {
        if (document.hidden || !phoneLandscape) { sendNeutral(socket); return; }
        const buttons = Array(16).fill(false);
        socket.send(JSON.stringify({axes: phoneAxes.current, buttons}));
        return;
      }
      const pad = selectedGamepad();
      if (!pad) { sendNeutral(socket); return; }
      if (pad.mapping !== 'standard' || pad.axes.length < 4 || pad.buttons.length < 6) {
        sendNeutral(socket); return;
      }
      if (document.hidden) { sendNeutral(socket); return; }
      const pressed = pad.buttons[0].pressed;
      if (pressed && !previousA.current) requestModeSwitch();
      previousA.current = pressed;
      const buttons = pad.buttons.map(b => b.pressed);
      buttons[0] = false;
      socket.send(JSON.stringify({axes: pad.axes.slice(0, 4), buttons}));
    }, 33);
    const neutral = () => { if (gamepadSocket.current?.readyState === WebSocket.OPEN) sendNeutral(gamepadSocket.current); };
    document.addEventListener('visibilitychange', neutral);
    return () => { clearInterval(timer); neutral(); document.removeEventListener('visibilitychange', neutral); };
  }, [authorized, control, controlSource, phoneLandscape]);

  function toggleControl(source) {
    if (wantControl) {
      setWantControl(false);
      if (controlSource === source) return;
      setControlMessage('Control released. Tap Take control again to switch input.');
      return;
    }
    setControlSource(source);
    setWantControl(true);
  }

  function setPhoneStick(offset, x, y) {
    const next = [...phoneAxes.current];
    next[offset] = x;
    next[offset + 1] = y;
    phoneAxes.current = next;
  }

  async function login(event) {
    event.preventDefault();
    const response = await fetch('/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({token})});
    if (!response.ok) { setMessage('Invalid operator token'); return; }
    setToken(''); setMessage(''); setAuthorized(true);
  }

  async function posture(name) {
    setBusy(true); setPostureMessage(`${name} requested…`);
    try {
      const response = await fetch(`/api/posture/${name}`, {method: 'POST'});
      const result = await response.json();
      if (name === 'lay' && !result.success && result.message?.startsWith('MOVING_CONFIRMATION_REQUIRED:')) {
        if (window.confirm('The robot is moving. Start the lay-down sequence anyway? This may cause a fall.')) {
          const overrideResponse = await fetch('/api/posture/lay_override', {method: 'POST'});
          const override = await overrideResponse.json();
          setPostureMessage(override.success ? 'Lay down completed' : `Lay down failed: ${override.message || overrideResponse.status}`);
        } else {
          setPostureMessage('Lay down cancelled');
        }
        return;
      }
      setPostureMessage(result.success ? `${name} completed` : `${name} failed: ${result.message || response.status}`);
    } catch (error) { setPostureMessage(`Posture request failed: ${error}`); }
    finally { setBusy(false); }
  }

  if (!authorized) return <main className="login"><h1>Go2 Monitor</h1><form onSubmit={login}><label>Operator token<input type="password" value={token} onChange={e => setToken(e.target.value)} autoFocus /></label><button>Sign in</button></form><p>{message}</p></main>;

  const postureValue = value(data, 'posture');
  const modeValue = value(data, 'mode');
  const joints = value(data, 'joints') || [];
  const imu = value(data, 'imu');
  const odom = value(data, 'odom');
  const active = value(data, 'active_command');
  const diagnostics = value(data, 'diagnostics') || [];
  const connection = data.connection || {};
  const controllerOnline = connected && connection.controller;
  const robotOnline = controllerOnline && connection.robot;
  const input = value(data, 'controller_input');
  const controllerDiagnostic = diagnostics.find(d => d.name === 'go2_locomotion_controller');
  const measuredRate = controllerOnline ? Number(controllerDiagnostic?.values?.control_rate_hz) : NaN;
  const rateAvailable = controllerOnline && controllerDiagnostic?.values?.control_rate_hz !== undefined && Number.isFinite(measuredRate) && measuredRate > 0;
  const targetRate = Number(controllerDiagnostic?.values?.control_target_rate_hz) || 50;
  const inputActive = control && controllerDiagnostic?.values?.manual_input_active === 'True';
  const postureFresh = age(data, 'posture') < 1;
  const phoneStanding = postureFresh && (postureValue === 1 || postureValue === 4);
  const phoneLying = postureFresh && postureValue === 0;
  return <main>
    <header><div><span className="eyebrow">GO2 · ROS 2</span><h1>Status monitor</h1></div><div className="connection-badges"><span className={`badge ${connected ? 'ok' : 'bad'}`}>Web {connected ? 'connected' : 'disconnected'}</span><span className={`badge ${controllerOnline ? 'ok' : 'bad'}`}>Controller {controllerOnline ? 'connected' : 'disconnected'}</span><span className={`badge ${robotOnline ? 'ok' : 'bad'}`}>Robot {robotOnline ? 'connected' : 'disconnected'}</span></div></header>
    <div className="emergency-control"><button className="emergency-button" disabled={!controllerOnline} onClick={() => { if (window.confirm('Put the robot into soft damping now? The robot may collapse. Restart the controller to recover.')) posture('emergency'); }}>Emergency damping</button><span>{controllerDiagnostic?.values?.emergency_damping === 'True' ? 'Damping latched · Restart controller to recover' : 'Kp 0 · Kd 1'}</span></div>
    <nav className="tabs"><button className={tab === 'Status' ? 'selected' : ''} onClick={() => setTab('Status')}>Status</button><button className={tab === 'Controller' ? 'selected' : ''} onClick={() => setTab('Controller')}>Controller</button><button className={tab === 'Joints' ? 'selected' : ''} onClick={() => setTab('Joints')}>Joints</button><button className={`phone-tab ${tab === 'Phone control' ? 'selected' : ''}`} onClick={() => setTab('Phone control')}>Phone control</button></nav>
    {!controllerOnline && <p className="connection-hint">{connected ? connection.reason || 'Waiting for controller status. Check ROS_DOMAIN_ID on both processes.' : 'Web status stream disconnected.'}</p>}
    {tab === 'Phone control' ? <section className="phone-control">
      <div className="phone-hud-top"><div><div className="phone-hud-kicker">GO2 / REMOTE INTERFACE</div><h2>Drive console</h2></div><div className={`phone-hud-state ${control && controlSource === 'phone' ? 'live' : ''}`}><span className="phone-hud-dot" />{control && controlSource === 'phone' ? 'CONTROL ACTIVE' : 'VIEW ONLY'}</div></div>
      <div className="phone-hud-meta"><span>LOCOMOTION <strong>{age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'Unknown'}</strong></span><span>POSTURE <strong>{age(data, 'posture') < 1 ? postureNames[postureValue] || 'Unknown' : 'Unknown'}</strong></span></div>
      {!phoneLandscape ? <div className="phone-rotate-prompt"><span aria-hidden="true">↻</span><strong>Rotate to landscape</strong><p>Touch sticks are available in landscape orientation.</p></div> : <>
      <div className="phone-control-actions"><button disabled={!controllerOnline} onClick={() => toggleControl('phone')}>{wantControl && controlSource === 'phone' ? 'Release control' : 'Take control'}</button><button className="secondary" disabled={!control || controlSource !== 'phone'} onClick={requestModeSwitch}>Switch mode</button></div>
        <div className="touch-sticks"><TouchStick label="MOVE / STRAFE" onMove={(x, y) => setPhoneStick(0, x, y)} /><div className="phone-hud-center"><span>GO2</span><small>TELEOP</small></div><TouchStick label="TURN / YAW" onMove={(x, y) => setPhoneStick(2, x, y)} /></div>
        {controlMessage && <p className="phone-control-message">{controlMessage}</p>}
      </>}
      <div className="phone-posture-actions"><span>POSTURE</span><button className={`posture-button ${phoneStanding ? 'current' : ''}`} aria-pressed={phoneStanding} disabled={busy || !robotOnline || !connection.stand_service} onClick={() => posture('stand')}>Stand up</button><button className={`posture-button ${phoneLying ? 'current' : ''}`} aria-pressed={phoneLying} disabled={busy || !robotOnline || !connection.lay_service} onClick={() => posture('lay')}>Lay down</button></div><p className="result">{postureMessage}</p>
    </section> : tab === 'Joints' ? <section className="joint-panel"><div className="label">Joint positions</div><h2>{age(data, 'joints') < 1 ? `${joints.length} motors` : 'Waiting for state'}</h2><p>Angles in degrees. Center is 0°; each half of a bar spans 180°.</p><div className="joint-positions">{joints.map(j => <JointPosition key={j.name} joint={j} />)}</div></section> : tab === 'Controller' ? <div className="controller-columns"><div className="controller-column">
      <section className="control-rate-card"><div className="label">Hardware control loop</div><div className={`control-rate ${rateAvailable && measuredRate < targetRate * .95 ? 'slow' : ''}`}>{rateAvailable ? measuredRate.toFixed(1) : '—'} <span>Hz</span></div><p>Target: {targetRate} Hz · {rateAvailable ? (measuredRate >= targetRate * .95 ? 'Near target' : 'Below target') : 'Waiting for a fresh measurement'}</p>{controllerDiagnostic?.values?.control_max_step_ms !== undefined && <p>Max step: {controllerOnline ? controllerDiagnostic?.values?.control_max_step_ms || '—' : '—'} ms · Max interval: {controllerOnline ? controllerDiagnostic?.values?.control_max_interval_ms || '—' : '—'} ms</p>}</section>
      <section><div className="label">Inference test</div><h2>{controllerDiagnostic?.values?.inference_test === 'True' ? 'Motor output disabled' : 'Inactive'}</h2><p>Enable only while laid down. Posture changes are blocked during testing.</p><p>{controllerDiagnostic?.values?.inference_ms !== undefined && <>Inference: {controllerDiagnostic.values.inference_ms} ms · </>}Loop: {rateAvailable ? measuredRate.toFixed(1) : '—'} Hz</p><button disabled={busy || !controllerOnline} onClick={() => posture(controllerDiagnostic?.values?.inference_test === 'True' ? 'test_disable' : 'test_enable')}>{controllerDiagnostic?.values?.inference_test === 'True' ? 'Disable inference test' : 'Enable inference test'}</button><p className="result">{postureMessage}</p></section>
      <section><div className="label">ROS input received</div><h2>{age(data, 'controller_input') < 1 ? 'Fresh' : 'Stale'}</h2><div className="metrics"><Metric label="Left X" v={input?.axes?.[0]}/><Metric label="Left Y" v={input?.axes?.[1]}/><Metric label="Right X" v={input?.axes?.[2]}/><Metric label="Right Y" v={input?.axes?.[3]}/></div><p>RB: {input?.buttons?.[5] ? 'held' : 'released'} · A: {input?.buttons?.[0] ? 'pressed' : 'released'}</p></section>
      </div><div className="controller-column">
      <section><div className="label">Control path</div><h2>{controllerOnline ? 'Controller online' : 'Controller unavailable'}</h2><p>ROS input: {age(data, 'controller_input') < 1 ? 'receiving' : 'no recent messages'}</p><p>Stand service: {connection.stand_service ? 'ready' : 'unavailable'} · Lay service: {connection.lay_service ? 'ready' : 'unavailable'}</p><p>{connection.reason}</p></section>
      <section><div className="label">Active policy command</div><h2>{age(data, 'active_command') < 1 ? 'Fresh' : 'Stale'}</h2><div className="metrics"><Metric label="Forward" v={active?.[0]} unit="m/s"/><Metric label="Lateral" v={active?.[1]} unit="m/s"/><Metric label="Yaw" v={active?.[2]} unit="rad/s"/></div></section>
      </div><div className="controller-column">
      <section><div className="label">Browser Xbox controller</div><h2>{control && controlSource === 'gamepad' ? 'Control lease active' : 'View only'}</h2><button className="secondary" disabled={!controllerOnline} onClick={() => toggleControl('gamepad')}>{wantControl && controlSource === 'gamepad' ? 'Release control' : 'Take control'}</button><p className="small">{gamepad}</p><p>{controlMessage}</p><p>Move the left stick to drive. Press A to switch controller/navigation mode.</p></section>
      <section><div className="label">Controller diagnostics</div><h2>{controllerOnline ? controllerDiagnostic?.message : 'No fresh diagnostics received'}</h2><p>Input: {controllerDiagnostic?.values?.input_source || 'unknown'} · Joy fresh: {controllerDiagnostic?.values?.browser_joy_fresh || 'unknown'}</p>{controllerDiagnostic?.values?.simulation_realtime_factor !== undefined && <p>Simulation: {controllerDiagnostic.values.simulation_realtime_factor}× real time · Control: {controllerDiagnostic.values.control_step_ms || '—'} ms · Physics: {controllerDiagnostic.values.physics_step_ms || '—'} ms</p>}<p>LowState: {controllerDiagnostic?.values?.low_state_fresh || 'unknown'} · Age: {controllerDiagnostic?.values?.low_state_age_ms || '—'} ms</p><p>{controllerDiagnostic?.values?.step_overruns !== undefined && <>Overruns: {controllerDiagnostic.values.step_overruns} · </>}Mode: {age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'No fresh mode'}</p></section>
      </div>
    </div> : <div className="status-layout"><div className="status-top"><div className="status-top-left">
      <section className="hero posture-card"><div className="label">Robot posture</div><div className="big">{age(data, 'posture') < 1 ? postureNames[postureValue] || 'Unknown' : 'No fresh status'}</div><p>Mode: {age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'Unknown'}</p><div className="actions"><button disabled={busy || !robotOnline || !connection.stand_service} onClick={() => posture('stand')}>Stand up</button><button className="secondary" disabled={busy || !robotOnline || !connection.lay_service} onClick={() => posture('lay')}>Lay down</button></div><p className="result">{postureMessage}</p></section>
      <section><div className="label">Browser Xbox controller</div><h2>{control && controlSource === 'gamepad' ? 'Control enabled' : 'View only'}</h2><button className="secondary" disabled={!controllerOnline} onClick={() => toggleControl('gamepad')}>{wantControl && controlSource === 'gamepad' ? 'Release control' : 'Take control'}</button><p className="small">{gamepad}</p><p>{controlMessage}</p><div className="metrics"><Metric label="Left X" v={axes[0]}/><Metric label="Left Y" v={axes[1]}/><Metric label="Right X" v={axes[2]}/></div><p>Move the left stick to drive. Press <strong>A</strong> to switch controller/navigation mode.</p><span className={`badge ${inputActive ? 'ok' : ''}`}>{inputActive ? 'Input active' : 'Input inactive'}</span></section>
      </div>
      <div className="status-top-right">
      <RobotView joints={joints} imu={imu} odom={age(data, 'odom') < 1 ? odom : null} fresh={age(data, 'joints') < 1 && age(data, 'imu') < 1} />
      <div className="status-pose-metrics">
      <section className="control-rate-card"><div className="label">Hardware control loop</div><div className={`control-rate ${rateAvailable && measuredRate < targetRate * .95 ? 'slow' : ''}`}>{rateAvailable ? measuredRate.toFixed(1) : '—'} <span>Hz</span></div><p>Target: {targetRate} Hz · {rateAvailable ? (measuredRate >= targetRate * .95 ? 'Near target' : 'Below target') : 'Waiting for a fresh measurement'}</p></section>
      <section><div className="label">Odometry</div><h2>{age(data, 'odom') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="X" v={odom?.position?.[0]} unit="m"/><Metric label="Y" v={odom?.position?.[1]} unit="m"/><Metric label="Speed X" v={odom?.linear_velocity?.[0]} unit="m/s"/></div></section>
      </div></div></div><div className="status-bottom">
      <section><div className="label">Active policy command</div><h2>{age(data, 'active_command') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Forward" v={active?.[0]} unit="m/s"/><Metric label="Lateral" v={active?.[1]} unit="m/s"/><Metric label="Yaw" v={active?.[2]} unit="rad/s"/></div></section>
      <section><div className="label">IMU</div><h2>{age(data, 'imu') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Gyro X" v={imu?.angular_velocity?.[0]} unit="rad/s"/><Metric label="Gyro Y" v={imu?.angular_velocity?.[1]} unit="rad/s"/><Metric label="Gyro Z" v={imu?.angular_velocity?.[2]} unit="rad/s"/></div></section>
      </div><section className="status-diagnostics"><div className="label">Diagnostics</div>{diagnostics.length ? diagnostics.map(d => <p key={d.name}><strong>{d.name}</strong> · {d.message}</p>) : <p>No controller diagnostics yet</p>}</section>
    </div>}
  </main>;
}

function sendNeutral(socket) { socket.send(JSON.stringify({axes: [0,0,0,0], buttons: Array(16).fill(false)})); }
function selectedGamepad() { try { return [...(navigator.getGamepads?.() || [])].find(p => p?.connected); } catch { return null; } }
function Metric({label, v, unit}) { return <div><span>{label}</span><strong>{number(v)} <small>{unit}</small></strong></div>; }

createRoot(document.getElementById('root')).render(<App />);
