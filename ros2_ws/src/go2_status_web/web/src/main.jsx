import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const WS = `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}`;
const postureNames = ['Laid down', 'Standing', 'Standing up', 'Laying down', 'Stand holding'];
const modeNames = ['Controller', 'Navigation'];
const value = (data, key) => data[key]?.value;
const age = (data, key) => data[key] ? (Date.now() / 1000 - data[key].received_at) : Infinity;
const number = (v, n = 2) => Number.isFinite(v) ? v.toFixed(n) : '—';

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
  const [busy, setBusy] = useState(false);
  const gamepadSocket = useRef(null);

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
        setControl(Boolean(reply.accepted));
        setControlMessage(reply.accepted ? 'Control lease active' : reply.reason || 'Control request rejected');
        if (!reply.accepted) setWantControl(false);
      };
      padWs.onclose = () => { setControl(false); if (!stopped) { setControlMessage('Gamepad connection closed; retrying'); padRetry = setTimeout(openPad, 1000); } };
    }
    openPad();
    return () => { stopped = true; clearTimeout(padRetry); padWs?.close(); gamepadSocket.current = null; setControl(false); };
  }, [authorized, wantControl]);

  useEffect(() => {
    if (!authorized || !control) return;
    const timer = setInterval(() => {
      const socket = gamepadSocket.current;
      if (!socket || socket.readyState !== WebSocket.OPEN) return;
      const pad = selectedGamepad();
      if (!pad) { sendNeutral(socket); return; }
      if (pad.mapping !== 'standard' || pad.axes.length < 4 || pad.buttons.length < 6) {
        sendNeutral(socket); return;
      }
      if (document.hidden) { sendNeutral(socket); return; }
      socket.send(JSON.stringify({axes: pad.axes.slice(0, 4), buttons: pad.buttons.map(b => b.pressed)}));
    }, 33);
    const neutral = () => { if (gamepadSocket.current?.readyState === WebSocket.OPEN) sendNeutral(gamepadSocket.current); };
    document.addEventListener('visibilitychange', neutral);
    return () => { clearInterval(timer); neutral(); document.removeEventListener('visibilitychange', neutral); };
  }, [authorized, control]);

  async function login(event) {
    event.preventDefault();
    const response = await fetch('/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({token})});
    if (!response.ok) { setMessage('Invalid operator token'); return; }
    setToken(''); setMessage(''); setAuthorized(true);
  }

  async function posture(name) {
    if (!window.confirm(`${name === 'stand' ? 'Stand up' : 'Lay down'} the robot?`)) return;
    setBusy(true); setPostureMessage(`${name} requested…`);
    try {
      const response = await fetch(`/api/posture/${name}`, {method: 'POST'});
      const result = await response.json();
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
  const inputActive = control && controllerDiagnostic?.values?.manual_input_active === 'True';
  return <main>
    <header><div><span className="eyebrow">GO2 · ROS 2</span><h1>Status monitor</h1></div><div className="connection-badges"><span className={`badge ${connected ? 'ok' : 'bad'}`}>Web {connected ? 'connected' : 'disconnected'}</span><span className={`badge ${controllerOnline ? 'ok' : 'bad'}`}>Controller {controllerOnline ? 'connected' : 'disconnected'}</span><span className={`badge ${robotOnline ? 'ok' : 'bad'}`}>Robot {robotOnline ? 'connected' : 'disconnected'}</span></div></header>
    <nav className="tabs"><button className={tab === 'Status' ? 'selected' : ''} onClick={() => setTab('Status')}>Status</button><button className={tab === 'Controller' ? 'selected' : ''} onClick={() => setTab('Controller')}>Controller</button></nav>
    {!controllerOnline && <p className="connection-hint">{connected ? connection.reason || 'Waiting for controller status. Check ROS_DOMAIN_ID on both processes.' : 'Web status stream disconnected.'}</p>}
    {tab === 'Controller' ? <div className="grid">
      <section><div className="label">Control path</div><h2>{controllerOnline ? 'Controller online' : 'Controller unavailable'}</h2><p>ROS input: {age(data, 'controller_input') < 1 ? 'receiving' : 'no recent messages'}</p><p>Stand service: {connection.stand_service ? 'ready' : 'unavailable'} · Lay service: {connection.lay_service ? 'ready' : 'unavailable'}</p><p>{connection.reason}</p></section>
      <section><div className="label">Browser Xbox controller</div><h2>{control ? 'Control lease active' : 'View only'}</h2><button className="secondary" disabled={!controllerOnline} onClick={() => setWantControl(!wantControl)}>{wantControl ? 'Release control' : 'Take control'}</button><p className="small">{gamepad}</p><p>{controlMessage}</p><p>Move the left stick to drive. Press A to switch controller/navigation mode.</p></section>
      <section><div className="label">ROS input received</div><h2>{age(data, 'controller_input') < 1 ? 'Fresh' : 'Stale'}</h2><div className="metrics"><Metric label="Left X" v={input?.axes?.[0]}/><Metric label="Left Y" v={input?.axes?.[1]}/><Metric label="Right X" v={input?.axes?.[2]}/><Metric label="Right Y" v={input?.axes?.[3]}/></div><p>RB: {input?.buttons?.[5] ? 'held' : 'released'} · A: {input?.buttons?.[0] ? 'pressed' : 'released'}</p></section>
      <section><div className="label">Active policy command</div><h2>{age(data, 'active_command') < 1 ? 'Fresh' : 'Stale'}</h2><div className="metrics"><Metric label="Forward" v={active?.[0]} unit="m/s"/><Metric label="Lateral" v={active?.[1]} unit="m/s"/><Metric label="Yaw" v={active?.[2]} unit="rad/s"/></div></section>
      <section className="hero"><div className="label">Controller diagnostics</div><h2>{controllerOnline ? controllerDiagnostic?.message : 'No fresh diagnostics received'}</h2><p>Input source: {controllerDiagnostic?.values?.input_source || 'unknown'} · Joy received by controller: {controllerDiagnostic?.values?.browser_joy_fresh || 'unknown'} · Manual input active: {controllerDiagnostic?.values?.manual_input_active || 'unknown'}</p><p>Simulation speed: {controllerDiagnostic?.values?.simulation_realtime_factor || '—'}× real time · Control step: {controllerDiagnostic?.values?.control_step_ms || '—'} ms · Physics step: {controllerDiagnostic?.values?.physics_step_ms || '—'} ms</p><p>LowState fresh: {controllerDiagnostic?.values?.low_state_fresh || 'unknown'} · Step overruns: {controllerDiagnostic?.values?.step_overruns || 'unknown'}</p><p>Mode: {age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'No fresh mode'}</p></section>
    </div> : <div className="grid">
      <section className="hero"><div className="label">Robot posture</div><div className="big">{age(data, 'posture') < 1 ? postureNames[postureValue] || 'Unknown' : 'No fresh status'}</div><p>Mode: {age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'Unknown'}</p><div className="actions"><button disabled={busy || !robotOnline || !connection.stand_service} onClick={() => posture('stand')}>Stand up</button><button className="secondary" disabled={busy || !robotOnline || !connection.lay_service} onClick={() => posture('lay')}>Lay down</button></div><p className="result">{postureMessage}</p></section>
      <section><div className="label">Browser Xbox controller</div><h2>{control ? 'Control enabled' : 'View only'}</h2><button className="secondary" disabled={!controllerOnline} onClick={() => setWantControl(!wantControl)}>{wantControl ? 'Release control' : 'Take control'}</button><p className="small">{gamepad}</p><p>{controlMessage}</p><div className="metrics"><Metric label="Left X" v={axes[0]}/><Metric label="Left Y" v={axes[1]}/><Metric label="Right X" v={axes[2]}/></div><p>Move the left stick to drive. Press <strong>A</strong> to switch controller/navigation mode.</p><span className={`badge ${inputActive ? 'ok' : ''}`}>{inputActive ? 'Input active' : 'Input inactive'}</span></section>
      <section><div className="label">Active policy command</div><h2>{age(data, 'active_command') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Forward" v={active?.[0]} unit="m/s"/><Metric label="Lateral" v={active?.[1]} unit="m/s"/><Metric label="Yaw" v={active?.[2]} unit="rad/s"/></div></section>
      <section><div className="label">Odometry</div><h2>{age(data, 'odom') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="X" v={odom?.position?.[0]} unit="m"/><Metric label="Y" v={odom?.position?.[1]} unit="m"/><Metric label="Speed X" v={odom?.linear_velocity?.[0]} unit="m/s"/></div></section>
      <section><div className="label">IMU</div><h2>{age(data, 'imu') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Gyro X" v={imu?.angular_velocity?.[0]} unit="rad/s"/><Metric label="Gyro Y" v={imu?.angular_velocity?.[1]} unit="rad/s"/><Metric label="Gyro Z" v={imu?.angular_velocity?.[2]} unit="rad/s"/></div></section>
      <section className="wide"><div className="label">Joint positions</div><h2>{age(data, 'joints') < 1 ? '12 motors' : 'Waiting for state'}</h2><div className="joints">{joints.map(j => <div key={j.name}><span>{j.name}</span><strong>{number(j.position, 3)} rad</strong></div>)}</div></section>
      <section className="wide"><div className="label">Diagnostics</div>{diagnostics.length ? diagnostics.map(d => <p key={d.name}><strong>{d.name}</strong> · {d.message}</p>) : <p>No controller diagnostics yet</p>}</section>
    </div>}
  </main>;
}

function sendNeutral(socket) { socket.send(JSON.stringify({axes: [0,0,0,0], buttons: Array(16).fill(false)})); }
function selectedGamepad() { try { return [...(navigator.getGamepads?.() || [])].find(p => p?.connected); } catch { return null; } }
function Metric({label, v, unit}) { return <div><span>{label}</span><strong>{number(v)} <small>{unit}</small></strong></div>; }

createRoot(document.getElementById('root')).render(<App />);
