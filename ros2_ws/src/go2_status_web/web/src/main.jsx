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
  const [data, setData] = useState({});
  const [connected, setConnected] = useState(false);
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
        if (reply.reason) setGamepad(reply.reason);
      };
      padWs.onclose = () => { setControl(false); if (!stopped) padRetry = setTimeout(openPad, 1000); };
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
      if (!pad) { setGamepad('No gamepad detected; press a button to connect'); setAxes([0,0,0,0]); sendNeutral(socket); return; }
      if (pad.mapping !== 'standard' || pad.axes.length < 4 || pad.buttons.length < 6) {
        setGamepad('Unsupported gamepad mapping'); sendNeutral(socket); return;
      }
      setGamepad(pad.id);
      setAxes(pad.axes.slice(0, 4));
      if (document.hidden || !document.hasFocus()) { sendNeutral(socket); return; }
      socket.send(JSON.stringify({axes: pad.axes.slice(0, 4), buttons: pad.buttons.map(b => b.pressed)}));
    }, 33);
    const neutral = () => { if (gamepadSocket.current?.readyState === WebSocket.OPEN) sendNeutral(gamepadSocket.current); };
    window.addEventListener('blur', neutral);
    document.addEventListener('visibilitychange', neutral);
    return () => { clearInterval(timer); neutral(); window.removeEventListener('blur', neutral); document.removeEventListener('visibilitychange', neutral); };
  }, [authorized, control]);

  async function login(event) {
    event.preventDefault();
    const response = await fetch('/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({token})});
    if (!response.ok) { setMessage('Invalid operator token'); return; }
    setToken(''); setMessage(''); setAuthorized(true);
  }

  async function posture(name) {
    if (!window.confirm(`${name === 'stand' ? 'Stand up' : 'Lay down'} the robot?`)) return;
    setBusy(true); setMessage(`${name} requested…`);
    try {
      const response = await fetch(`/api/posture/${name}`, {method: 'POST'});
      const result = await response.json();
      setMessage(result.success ? `${name} completed` : `${name} failed: ${result.message || response.status}`);
    } catch (error) { setMessage(`Request failed: ${error}`); }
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
  const rb = selectedGamepad()?.buttons?.[5]?.pressed;
  return <main>
    <header><div><span className="eyebrow">GO2 · ROS 2</span><h1>Status monitor</h1></div><span className={`badge ${connected ? 'ok' : 'bad'}`}>{connected ? 'Connected' : 'Disconnected'}</span></header>
    <div className="grid">
      <section className="hero"><div className="label">Robot posture</div><div className="big">{age(data, 'posture') < 1 ? postureNames[postureValue] || 'Unknown' : 'No fresh status'}</div><p>Mode: {age(data, 'mode') < 1 ? modeNames[modeValue] || 'Unknown' : 'Unknown'}</p><div className="actions"><button disabled={busy || !connected} onClick={() => posture('stand')}>Stand up</button><button className="secondary" disabled={busy || !connected} onClick={() => posture('lay')}>Lay down</button></div><p className="result">{message}</p></section>
      <section><div className="label">Browser Xbox controller</div><h2>{control ? 'Control enabled' : 'View only'}</h2><button className="secondary" onClick={() => setWantControl(!wantControl)}>{wantControl ? 'Release control' : 'Take control'}</button><p className="small">{gamepad}</p><div className="metrics"><Metric label="Left X" v={axes[0]}/><Metric label="Left Y" v={axes[1]}/><Metric label="Right X" v={axes[2]}/></div><p>Hold <strong>RB</strong> to drive manually. Press <strong>A</strong> to switch controller/navigation mode.</p><span className={`badge ${rb && control ? 'ok' : ''}`}>{rb && control ? 'RB held' : 'Manual motion gated'}</span></section>
      <section><div className="label">Active policy command</div><h2>{age(data, 'active_command') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Forward" v={active?.[0]} unit="m/s"/><Metric label="Lateral" v={active?.[1]} unit="m/s"/><Metric label="Yaw" v={active?.[2]} unit="rad/s"/></div></section>
      <section><div className="label">Odometry</div><h2>{age(data, 'odom') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="X" v={odom?.position?.[0]} unit="m"/><Metric label="Y" v={odom?.position?.[1]} unit="m"/><Metric label="Speed X" v={odom?.linear_velocity?.[0]} unit="m/s"/></div></section>
      <section><div className="label">IMU</div><h2>{age(data, 'imu') < 1 ? 'Receiving' : 'Stale'}</h2><div className="metrics"><Metric label="Gyro X" v={imu?.angular_velocity?.[0]} unit="rad/s"/><Metric label="Gyro Y" v={imu?.angular_velocity?.[1]} unit="rad/s"/><Metric label="Gyro Z" v={imu?.angular_velocity?.[2]} unit="rad/s"/></div></section>
      <section className="wide"><div className="label">Joint positions</div><h2>{age(data, 'joints') < 1 ? '12 motors' : 'Waiting for state'}</h2><div className="joints">{joints.map(j => <div key={j.name}><span>{j.name}</span><strong>{number(j.position, 3)} rad</strong></div>)}</div></section>
      <section className="wide"><div className="label">Diagnostics</div>{diagnostics.length ? diagnostics.map(d => <p key={d.name}><strong>{d.name}</strong> · {d.message}</p>) : <p>No controller diagnostics yet</p>}</section>
    </div>
  </main>;
}

function sendNeutral(socket) { socket.send(JSON.stringify({axes: [0,0,0,0], buttons: Array(16).fill(false)})); }
function selectedGamepad() { try { return [...(navigator.getGamepads?.() || [])].find(p => p?.connected); } catch { return null; } }
function Metric({label, v, unit}) { return <div><span>{label}</span><strong>{number(v)} <small>{unit}</small></strong></div>; }

createRoot(document.getElementById('root')).render(<App />);
