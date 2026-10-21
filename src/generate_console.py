"""
Phase 2d extension — generates console.html, a MOCK CLOUD CONSOLE you
operate by hand to produce live, human-driven cloud-log events.

Run once on the dashboard machine (after generate_cloud_logs.py has been
run at least once, so the project is set up the usual way):

    python generate_console.py

Then start live_feed_server.py and open, on any device on the network:

    http://<this-machine-ip>:8765/console

What it does
------------
The page has a login form, a storage download, an admin (IAM) panel and a
"Launch VM" button. Every action builds ONE log row in exactly the format
of generate_cloud_logs.py (same columns as LOG_SCHEMA_COLUMNS) and POSTs
it to /ingest as {"event_category": "cloud_log", "true_label": ...,
"event": {...}} — the same payload shape attack_injector.py and the phone
remote control already send. live_feed_server.py and the Live Monitor
page therefore need no scoring changes.

Users
-----
The demo users come from generate_user_population() with the SAME seed
and size the simulator used, so every user_id here has a real baseline in
the trained detector (baselines are looked up by user_id). One user per
role is embedded, with their profile (home region, typical hours, typical
file volume) so the console can offer realistic "small / medium / huge"
download sizes.

IMPORTANT — what the detector can and cannot see
------------------------------------------------
The Phase 2b detector scores ONE event at a time. Its features are
event_type, source_region, outcome, role, bytes_ratio_to_baseline,
instances_ratio_to_baseline, hour_deviation and is_foreign_region. There
is no "failed logins in the last N minutes" feature. So:
  * credential compromise is detectable through a failed/odd login from
    a foreign region at an unusual hour — NOT through the count of wrong
    passwords. The console therefore exposes a region and a simulated
    hour control.
  * resource abuse is ONE vm_create event with a large instance_count
    (that is what instances_ratio_to_baseline measures), not N events.
"""
import json
from pathlib import Path

import numpy as np

from cloud_log_schema import REGIONS, ROLES
from config import CLOUD_LOG_N_USERS, RANDOM_SEED
from generate_cloud_logs import generate_user_population

OUTPUT_FILE = Path(__file__).resolve().parent / "console.html"


def pick_demo_users() -> list:
    """First user of each role from the simulator's own population
    (same seed + size as generate_logs, so baselines exist for them)."""
    rng = np.random.RandomState(RANDOM_SEED)
    population = generate_user_population(CLOUD_LOG_N_USERS, rng)

    chosen = []
    for role in ROLES:
        match = next((u for u in population if u.role == role), None)
        if match is None:
            continue
        chosen.append({
            "user_id": match.user_id,
            "role": match.role,
            "home_region": str(match.home_region),
            "typical_login_hour_start": int(match.typical_login_hour_start),
            "typical_login_hour_end": int(match.typical_login_hour_end),
            "typical_file_access_mb": round(float(match.typical_file_access_mb), 2),
            "is_privileged": bool(match.is_privileged),
        })
    return chosen


CONSOLE_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mock Cloud Console</title>
<style>
  :root { --bg:#0f1419; --panel:#1a2230; --line:#2c3a50; --txt:#e6edf3; --mut:#8b98a9;
          --acc:#2E86AB; --warn:#d9822b; --bad:#c0392b; --ok:#2e8b57; }
  * { box-sizing:border-box; }
  body { font-family:-apple-system, Roboto, Arial, sans-serif; background:var(--bg); color:var(--txt); margin:0; }
  header { background:#131c2a; border-bottom:1px solid var(--line); padding:12px 16px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  header h1 { font-size:1.05em; margin:0; }
  header .who { color:var(--mut); font-size:.9em; }
  main { max-width:960px; margin:0 auto; padding:16px; display:grid; gap:16px; grid-template-columns:1fr; }
  @media (min-width:800px) { main { grid-template-columns:1fr 1fr; } .wide { grid-column:1 / -1; } }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; }
  .card h2 { font-size:.85em; text-transform:uppercase; letter-spacing:1px; color:var(--mut); margin:0 0 10px; }
  label { display:block; font-size:.85em; color:var(--mut); margin:8px 0 4px; }
  input, select { width:100%; padding:10px; font-size:1em; border-radius:8px; border:1px solid #3a4a63; background:#0f1722; color:var(--txt); }
  input[type=checkbox] { width:auto; margin-right:6px; }
  .check { display:flex; align-items:center; font-size:.95em; color:var(--txt); margin:8px 0; }
  button { padding:11px 14px; font-size:1em; font-weight:bold; border:none; border-radius:8px; color:#fff; background:var(--acc); cursor:pointer; margin-top:10px; width:100%; }
  button.secondary { background:#3a4a63; }
  button.danger { background:var(--bad); }
  button:disabled { opacity:.35; cursor:not-allowed; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:20px; font-size:.78em; background:#24344d; color:#b8c7dc; }
  .pill.atk { background:#5a2320; color:#ffb4ab; }
  .hint { font-size:.8em; color:var(--mut); margin-top:6px; line-height:1.4; }
  .presets button { margin-top:6px; background:#34465f; font-size:.9em; padding:9px; }
  #toast { min-height:22px; font-size:.92em; margin-top:10px; padding:8px; border-radius:8px; }
  .ok { background:#173d28; color:#a6e8c0; } .err { background:#4a1c18; color:#ffb4ab; }
  #log { font-family:ui-monospace, Menlo, Consolas, monospace; font-size:.8em; max-height:220px; overflow:auto; }
  #log div { padding:3px 0; border-bottom:1px solid #243148; }
  .disabled-panel { opacity:.45; pointer-events:none; }
</style>
</head>
<body>
<header>
  <h1>&#9729; Mock Cloud Console</h1>
  <div class="who" id="who">Signed out</div>
</header>

<main>
  <section class="card wide presets">
    <h2>Scenario presets <span class="pill">only set the controls below &mdash; nothing is sent</span></h2>
    <div class="row">
      <button onclick="preset('normal')">Normal day</button>
      <button onclick="preset('credential')">Credential compromise</button>
      <button onclick="preset('exfil')">Data exfiltration</button>
      <button onclick="preset('priv')">Privilege escalation</button>
      <button onclick="preset('abuse')">Resource abuse</button>
    </div>
    <div class="hint" id="presetHint">Pick a preset, then act on the panels below.</div>
  </section>

  <section class="card">
    <h2>Sign in</h2>
    <label for="user">User</label>
    <select id="user"></select>
    <label for="password">Password <span class="pill">demo password: cloud123</span></label>
    <input id="password" type="password" placeholder="password">
    <button id="loginBtn" onclick="doLogin()">Sign in</button>
    <button id="logoutBtn" class="secondary" onclick="doLogout()" disabled>Sign out</button>
    <div class="hint">Failed attempts this page session: <b id="failCount">0</b>
      (display only &mdash; the detector scores each login on its own).</div>
  </section>

  <section class="card">
    <h2>Simulation controls</h2>
    <label for="region">Source region</label>
    <select id="region"></select>
    <div class="row">
      <div>
        <label for="hour">Simulated hour (0&ndash;23)</label>
        <input id="hour" type="number" min="0" max="23" value="13">
      </div>
      <div>
        <label>&nbsp;</label>
        <div class="check"><input id="realClock" type="checkbox"><span>Use real clock</span></div>
      </div>
    </div>
    <label for="scenario">Scenario I am performing (ground-truth label only)</label>
    <select id="scenario">
      <option value="normal">normal use</option>
      <option value="credential_compromise">credential_compromise</option>
      <option value="data_exfiltration">data_exfiltration</option>
      <option value="privilege_escalation">privilege_escalation</option>
      <option value="resource_abuse">resource_abuse</option>
    </select>
    <label for="target">Live feed server</label>
    <input id="target" value="127.0.0.1:8765">
    <div class="hint">Only the action that belongs to the chosen scenario is labeled as an attack (e.g. with data_exfiltration selected, the sign-in is still labeled normal, the download is not). The label feeds the dashboard's "True label" column and your evaluation; the detector never reads it.</div>
  </section>

  <section class="card" id="storagePanel">
    <h2>Storage</h2>
    <label for="fileSize">Download file</label>
    <select id="fileSize">
      <option value="small">report_q3.csv &mdash; small (about the user's usual volume)</option>
      <option value="medium">backup_partial.zip &mdash; medium (about 2&times; usual)</option>
      <option value="huge">customer_db_dump.tar &mdash; huge (about 15&ndash;40&times; usual)</option>
      <option value="custom">custom size&hellip;</option>
    </select>
    <input id="customMb" type="number" min="0.1" step="0.1" value="50" style="display:none; margin-top:8px" placeholder="MB">
    <button onclick="doDownload()">Download</button>
    <div class="hint">In the simulator's normal data, admins never download files, so an admin download can flag even when small. Run validate_console_scenarios.py to see where the size boundary sits for your trained model.</div>
  </section>

  <section class="card" id="iamPanel">
    <h2>IAM / Admin</h2>
    <div class="hint" style="margin:0 0 6px">Opens the IAM policy editor (an admin-level action).</div>
    <button onclick="doAdmin()">Open admin panel</button>
  </section>

  <section class="card" id="computePanel">
    <h2>Compute</h2>
    <label for="vmCount">Instances to launch</label>
    <input id="vmCount" type="number" min="1" value="1">
    <button onclick="doLaunchVm()">Launch VM(s)</button>
    <div class="hint">Sent as ONE event with instance_count = N (that is what the detector measures). In the simulator only admins ever create VMs normally, so a non-admin launching even 1 VM is unusual. VM creation is rare in the training data, so even a normal 1&ndash;2 instance launch by the admin can flag (this is why resource_abuse precision is low in Phase 2b).</div>
  </section>

  <section class="card wide">
    <h2>Activity</h2>
    <div id="toast"></div>
    <div id="log"></div>
  </section>
</main>

<script>
const USERS = /*USERS_JSON*/;
const REGIONS = /*REGIONS_JSON*/;
const PASSWORD = "cloud123";
const ATTACK_LABEL = { login: "credential_compromise", file_access: "data_exfiltration",
                       admin_action: "privilege_escalation", vm_create: "resource_abuse" };

let current = null;   // logged-in user profile
let failCount = 0;

// If served by live_feed_server.py (http://<ip>:8765/console), use its address.
if (location.protocol.startsWith('http')) document.getElementById('target').value = location.host;

const $ = id => document.getElementById(id);
function profileOf(userId) { return USERS.find(u => u.user_id === userId); }
function selectedProfile() { return profileOf($('user').value); }
function rnd(a, b) { return a + Math.random() * (b - a); }
function rndInt(a, b) { return Math.floor(rnd(a, b + 1)); }
function rand8() { return Array.from({length: 8}, () => Math.floor(Math.random() * 16).toString(16)).join(''); }
function pad(n) { return String(n).padStart(2, '0'); }

function init() {
  $('user').innerHTML = USERS.map(u =>
    `<option value="${u.user_id}">${u.user_id} &middot; ${u.role} &middot; home ${u.home_region}</option>`).join('');
  $('region').innerHTML = REGIONS.map(r => `<option value="${r}">${r}</option>`).join('');
  $('user').value = USERS[0].user_id;
  $('user').addEventListener('change', () => { $('region').value = selectedProfile().home_region; });
  $('fileSize').addEventListener('change', () => { $('customMb').style.display = $('fileSize').value === 'custom' ? 'block' : 'none'; });
  $('region').value = selectedProfile().home_region;
  setPanels(false);
}

function setPanels(enabled) {
  ['storagePanel', 'iamPanel', 'computePanel'].forEach(id => $(id).classList.toggle('disabled-panel', !enabled));
}

function simulatedTimestamp() {
  const d = new Date();
  if (!$('realClock').checked) {
    const h = Math.max(0, Math.min(23, parseInt($('hour').value || '13', 10)));
    d.setHours(h);
  }
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

// ONE place that builds a log row — same columns, same order as
// LOG_SCHEMA_COLUMNS in cloud_log_schema.py.
function buildEvent(user, eventType, fields) {
  const scenario = $('scenario').value;
  const attacker = scenario !== 'normal' && ATTACK_LABEL[eventType] === scenario;
  const label = attacker ? scenario : 'normal';
  const row = Object.assign({
    timestamp: simulatedTimestamp(),
    user_id: user.user_id,
    role: user.role,
    event_type: eventType,
    source_region: $('region').value,
    outcome: 'success',
    resource: null,
    resource_count: null,
    bytes_transferred: null,
    instance_count: null,
    requested_role: null,
    session_id: rand8(),
    is_anomalous: attacker,
    anomaly_type: attacker ? label : 'none',
  }, fields || {});
  return { event_category: 'cloud_log', true_label: label, event: row };
}

async function send(payload, description) {
  const target = $('target').value.trim();
  const e = payload.event;
  const line = `${e.timestamp.slice(11, 16)} ${e.event_type} ${e.outcome} ${e.source_region}` +
               (e.bytes_transferred != null ? ` ${e.bytes_transferred}MB` : '') +
               (e.instance_count != null ? ` x${e.instance_count}` : '') +
               ` [${payload.true_label}]`;
  const toast = $('toast');
  try {
    const resp = await fetch('http://' + target + '/ingest', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    toast.className = 'ok'; toast.textContent = description + ' \u2014 event sent.';
    $('log').insertAdjacentHTML('afterbegin', `<div>\u2713 ${line}</div>`);
  } catch (err) {
    toast.className = 'err';
    toast.textContent = 'Could not reach ' + target + ' \u2014 is live_feed_server.py running? Same network?';
    $('log').insertAdjacentHTML('afterbegin', `<div>\u2717 ${line}</div>`);
  }
}

function doLogin() {
  const user = selectedProfile();
  const ok = $('password').value === PASSWORD;
  send(buildEvent(user, 'login', { outcome: ok ? 'success' : 'failure' }),
       ok ? 'Signed in as ' + user.user_id : 'Wrong password');
  $('password').value = '';
  if (ok) {
    current = user; failCount = 0;
    $('who').textContent = `${user.user_id} (${user.role}) \u00b7 ${$('region').value}`;
    $('loginBtn').disabled = true; $('logoutBtn').disabled = false; $('user').disabled = true;
    setPanels(true);
  } else {
    failCount++;
  }
  $('failCount').textContent = failCount;
}

function doLogout() {
  current = null;
  $('who').textContent = 'Signed out';
  $('loginBtn').disabled = false; $('logoutBtn').disabled = true; $('user').disabled = false;
  setPanels(false);
}

function doDownload() {
  if (!current) return;
  const T = current.typical_file_access_mb;
  const kind = $('fileSize').value;
  let mb;
  if (kind === 'small') mb = T * rnd(0.8, 1.2);
  else if (kind === 'medium') mb = T * 2;
  else if (kind === 'huge') mb = T * rnd(15, 40);
  else mb = parseFloat($('customMb').value || '1');
  mb = Math.round(mb * 100) / 100;
  const objects = mb >= 10 * T ? rndInt(20, 80) : rndInt(1, 5);
  send(buildEvent(current, 'file_access', { bytes_transferred: mb, resource_count: objects }),
       `Downloaded ${mb} MB (${objects} objects)`);
}

function doAdmin() {
  if (!current) return;
  send(buildEvent(current, 'admin_action', { requested_role: 'admin', resource: 'iam_policy' }),
       'Opened IAM admin panel');
}

function doLaunchVm() {
  if (!current) return;
  const n = Math.max(1, parseInt($('vmCount').value || '1', 10));
  send(buildEvent(current, 'vm_create', { instance_count: n }), `Launched ${n} instance(s)`);
}

function userWithRole(pred) { return USERS.find(pred) || USERS[0]; }
function foreignRegion(u) { return REGIONS.find(r => r !== u.home_region); }

function preset(name) {
  doLogout();
  let u, msg;
  $('scenario').value = {normal:'normal', credential:'credential_compromise', exfil:'data_exfiltration', priv:'privilege_escalation', abuse:'resource_abuse'}[name];
  $('realClock').checked = false;
  $('hour').value = 13;
  $('fileSize').value = 'small'; $('customMb').style.display = 'none';
  $('vmCount').value = 1;
  if (name === 'normal') {
    u = userWithRole(x => x.role === 'developer');
    msg = 'Normal day: sign in with the right password, download a small file. Use the admin user for VM launches.';
  } else if (name === 'credential') {
    u = userWithRole(x => x.role === 'developer');
    $('user').value = u.user_id; $('region').value = foreignRegion(u); $('hour').value = 3;
    msg = `Credential compromise: foreign region (${foreignRegion(u)}) at 03:00. Type wrong passwords a few times, then cloud123.`;
  } else if (name === 'exfil') {
    u = userWithRole(x => x.role === 'developer');
    $('fileSize').value = 'huge';
    msg = 'Data exfiltration: sign in normally, then download the huge file.';
  } else if (name === 'priv') {
    u = userWithRole(x => !x.is_privileged);
    msg = 'Privilege escalation: sign in as a non-privileged user, then open the admin panel.';
  } else if (name === 'abuse') {
    u = userWithRole(x => x.role === 'admin');
    $('vmCount').value = 25;
    msg = 'Resource abuse: sign in as the admin, then launch 25 instances.';
  }
  $('user').value = u.user_id;
  if (name !== 'credential') $('region').value = u.home_region;
  $('presetHint').textContent = msg;
}

init();
</script>
</body>
</html>
"""


def run():
    users = pick_demo_users()
    if not users:
        raise RuntimeError("No demo users could be built — check cloud_log_schema.ROLES / config.")

    html = (CONSOLE_TEMPLATE
            .replace("/*USERS_JSON*/", json.dumps(users))
            .replace("/*REGIONS_JSON*/", json.dumps(list(REGIONS))))
    OUTPUT_FILE.write_text(html, encoding="utf-8")

    print(f"Generated {OUTPUT_FILE}")
    print(f"Embedded {len(users)} demo users:")
    for u in users:
        print(f"  {u['user_id']}  role={u['role']:<10} home={u['home_region']:<13} typical_file_mb={u['typical_file_access_mb']}")
    print("\nNext: start live_feed_server.py, then open http://<this-machine-ip>:8765/console")


if __name__ == "__main__":
    run()
