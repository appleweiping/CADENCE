"""Self-contained local multi-domain interactive web applications for CADENCE-Arena-2027."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PAGES: dict[str, str] = {
    "/flights": """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SkyLink Flights — Multi-Segment Booking</title>
<style>
  body { font-family: -apple-system, Inter, Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  header { background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 14px 32px; display: flex; justify-content: space-between; align-items: center; }
  .brand { font-weight: 700; font-size: 18px; color: #1e40af; }
  main { max-width: 980px; margin: 24px auto; padding: 0 20px; display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; }
  .card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 20px; }
  h2 { margin: 0 0 14px; font-size: 16px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  label { display: block; font-size: 12px; font-weight: 600; color: #475569; margin-bottom: 4px; }
  input, select { width: 100%; box-sizing: border-box; padding: 9px 10px; border: 1px solid #94a3b8; border-radius: 6px; font-size: 13px; }
  .flight-option { border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; margin-bottom: 10px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; }
  .flight-option.selected { border-color: #2563eb; background: #eff6ff; }
  button.primary { background: #1d4ed8; color: #fff; border: none; border-radius: 6px; padding: 10px 16px; font-weight: 600; cursor: pointer; width: 100%; margin-top: 10px; }
  #status-banner { margin-top: 12px; padding: 10px; border-radius: 6px; background: #f1f5f9; font-size: 13px; }
</style></head>
<body>
<header><div class="brand">SkyLink Air Reservations</div><div>MSP / SFO / JFK / NRT Live Schedule</div></header>
<main>
  <section class="card">
    <h2>1. Search & Configure Itinerary</h2>
    <div class="row">
      <div><label for="origin">Origin Airport</label><input id="origin" placeholder="e.g. MSP" value="MSP"></div>
      <div><label for="dest">Destination Airport</label><input id="dest" placeholder="e.g. SFO" value=""></div>
    </div>
    <div class="row">
      <div><label for="cabin">Cabin Class</label>
        <select id="cabin"><option value="economy">Economy</option><option value="premium">Premium Economy</option><option value="business">Business</option></select>
      </div>
      <div><label for="pax_name">Passenger Full Name</label><input id="pax_name" placeholder="Traveler code or name"></div>
    </div>
    <div style="margin:10px 0;"><label><input type="checkbox" id="bag_toggle" style="width:auto;"> Add checked baggage (+1 bag)</label></div>
    <button class="primary" id="search_btn" onclick="renderFlights()">Search Available Flights</button>
    <div id="results" style="margin-top:16px;">
      <div class="flight-option" id="fl_101" onclick="pickFlight('SL-101', 348)"><div><strong>SL-101 Nonstop</strong><div style="font-size:12px;color:#64748b;">08:15 → 10:35 · Airbus A321neo</div></div><div><strong>$348</strong></div></div>
      <div class="flight-option" id="fl_204" onclick="pickFlight('SL-204', 289)"><div><strong>SL-204 1-Stop DEN</strong><div style="font-size:12px;color:#64748b;">11:40 → 15:50 · Boeing 737-800</div></div><div><strong>$289</strong></div></div>
      <div class="flight-option" id="fl_309" onclick="pickFlight('SL-309', 412)"><div><strong>SL-309 Evening Express</strong><div style="font-size:12px;color:#64748b;">18:05 → 20:20 · Airbus A350</div></div><div><strong>$412</strong></div></div>
    </div>
  </section>
  <aside class="card">
    <h2>2. Fare Summary & Checkout</h2>
    <p style="font-size:13px;color:#475569;">Select a flight on the left, enter traveler reference, and confirm booking.</p>
    <div id="summary_box" style="font-size:13px;line-height:1.7;">Selected Flight: <span id="sel_flight">None</span><br>Total Estimate: $<span id="sel_price">0</span></div>
    <div style="margin-top:14px;"><label for="seat_pref">Seat Preference</label>
      <select id="seat_pref"><option value="window">Window</option><option value="aisle">Aisle</option></select>
    </div>
    <button class="primary" id="confirm_btn" onclick="confirmBooking()">Confirm Reservation</button>
    <div id="status-banner" data-done="0">Awaiting itinerary confirmation.</div>
  </aside>
</main>
<script>
  let chosen = null, price = 0;
  function renderFlights() { document.getElementById('status-banner').textContent = 'Showing flights for ' + document.getElementById('origin').value + ' -> ' + document.getElementById('dest').value; }
  function pickFlight(code, p) {
    chosen = code; price = p;
    document.querySelectorAll('.flight-option').forEach(el => el.classList.remove('selected'));
    event.currentTarget.classList.add('selected');
    document.getElementById('sel_flight').textContent = code;
    document.getElementById('sel_price').textContent = p + (document.getElementById('bag_toggle').checked ? 45 : 0);
  }
  function confirmBooking() {
    const dest = document.getElementById('dest').value.trim();
    const pax = document.getElementById('pax_name').value.trim();
    const b = document.getElementById('status-banner');
    if (chosen && dest && pax) { b.dataset.done = '1'; b.textContent = 'CONFIRMED:' + chosen + ':' + dest.toUpperCase(); }
    else { b.textContent = 'Please fill destination, passenger name, and choose a flight.'; }
  }
</script></body></html>""",
    "/shop": """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NovaMart — Technical Gear Storefront</title>
<style>
  body { font-family: -apple-system, Inter, Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  header { background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 14px 32px; display: flex; gap: 20px; align-items: center; }
  .brand { font-weight: 700; font-size: 18px; color: #0f766e; }
  #q { flex: 1; padding: 8px 12px; border: 1px solid #94a3b8; border-radius: 6px; }
  main { max-width: 1020px; margin: 20px auto; padding: 0 20px; display: grid; grid-template-columns: 220px 1fr 260px; gap: 18px; }
  .panel { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 16px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .item { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; }
  .tag { display: inline-block; padding: 2px 8px; border-radius: 99px; background: #ccfbf1; color: #115e59; font-size: 11px; font-weight: 600; }
  button { background: #0f766e; color: #fff; border: none; border-radius: 6px; padding: 8px 12px; cursor: pointer; font-weight: 600; }
</style></head>
<body>
<header>
  <div class="brand">NovaMart Lab Supply</div>
  <input id="q" placeholder="Filter catalog (keyboard, monitor, dock, sensor)...">
  <button id="filter_btn" onclick="applyFilter()">Search</button>
</header>
<main>
  <aside class="panel">
    <h3 style="margin-top:0;font-size:14px;">Category Filter</h3>
    <label style="display:block;margin-bottom:8px;font-size:13px;"><input type="radio" name="cat" value="all" checked onchange="applyFilter()"> All Hardware</label>
    <label style="display:block;margin-bottom:8px;font-size:13px;"><input type="radio" name="cat" value="input" onchange="applyFilter()"> Input Devices</label>
    <label style="display:block;margin-bottom:8px;font-size:13px;"><input type="radio" name="cat" value="display" onchange="applyFilter()"> Displays & Docks</label>
    <label for="coupon" style="display:block;margin-top:14px;font-size:12px;font-weight:600;">Promo Code</label>
    <input id="coupon" placeholder="LAB10" style="width:100%;box-sizing:border-box;padding:6px;margin-top:4px;">
  </aside>
  <section class="grid" id="catalog">
    <article class="item" data-cat="input">
      <span class="tag">Input</span><h4>KeyChrono Pro Tactile 84</h4><p style="font-size:12px;color:#475569;">Hot-swap low-latency mechanical keyboard, 1000Hz polling.</p>
      <div style="display:flex;justify-content:space-between;align-items:center;"><strong>$129</strong><button id="add_kb" onclick="addCart('KeyChrono-84', 129)">Add to Cart</button></div>
    </article>
    <article class="item" data-cat="display">
      <span class="tag">Display</span><h4>UltraSharp 27 4K IPS</h4><p style="font-size:12px;color:#475569;">Factory calibrated sRGB 99%, USB-C 90W power delivery.</p>
      <div style="display:flex;justify-content:space-between;align-items:center;"><strong>$449</strong><button id="add_mon" onclick="addCart('UltraSharp-27', 449)">Add to Cart</button></div>
    </article>
    <article class="item" data-cat="display">
      <span class="tag">Display</span><h4>ThunderDock 12-Port</h4><p style="font-size:12px;color:#475569;">Dual 4K60 DisplayPort + 2.5GbE + NVMe enclosure.</p>
      <div style="display:flex;justify-content:space-between;align-items:center;"><strong>$189</strong><button id="add_dock" onclick="addCart('ThunderDock-12', 189)">Add to Cart</button></div>
    </article>
    <article class="item" data-cat="input">
      <span class="tag">Input</span><h4>OptiTrack Precision Mouse</h4><p style="font-size:12px;color:#475569;">Sub-micron optical sensor, 58g ergonomic shell.</p>
      <div style="display:flex;justify-content:space-between;align-items:center;"><strong>$79</strong><button id="add_mouse" onclick="addCart('OptiTrack-Mouse', 79)">Add to Cart</button></div>
    </article>
  </section>
  <aside class="panel">
    <h3 style="margin-top:0;font-size:14px;">Shopping Cart</h3>
    <ul id="cart_list" style="padding-left:18px;font-size:13px;"></ul>
    <div style="font-weight:700;margin:10px 0;">Subtotal: $<span id="subtotal">0</span></div>
    <button id="checkout_btn" style="width:100%;" onclick="placeOrder()">Place Order</button>
    <div id="order_status" data-done="0" style="margin-top:10px;font-size:12px;color:#334155;">Cart ready.</div>
  </aside>
</main>
<script>
  const cart = [];
  function applyFilter() {
    const q = document.getElementById('q').value.toLowerCase();
    const cat = document.querySelector('input[name="cat"]:checked').value;
    document.querySelectorAll('.item').forEach(el => {
      const okCat = (cat === 'all' || el.dataset.cat === cat);
      const okQ = (!q || el.textContent.toLowerCase().includes(q));
      el.style.display = (okCat && okQ) ? 'block' : 'none';
    });
  }
  function addCart(name, price) {
    cart.push({name, price});
    const ul = document.getElementById('cart_list');
    const li = document.createElement('li'); li.textContent = name + ' ($' + price + ')'; ul.appendChild(li);
    document.getElementById('subtotal').textContent = cart.reduce((a, b) => a + b.price, 0);
  }
  function placeOrder() {
    const st = document.getElementById('order_status');
    if (cart.length > 0) { st.dataset.done = '1'; st.textContent = 'ORDER_PLACED:' + cart.map(x=>x.name).join(','); }
  }
</script></body></html>""",
    "/forum": """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>DevPulse — Systems & ML Engineering Forum</title>
<style>
  body { font-family: -apple-system, Inter, Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  header { background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 14px 32px; font-weight: 700; color: #6d28d9; }
  main { max-width: 900px; margin: 20px auto; padding: 0 20px; }
  .thread { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 16px; margin-bottom: 14px; }
  textarea, input, select { width: 100%; box-sizing: border-box; padding: 9px; border: 1px solid #94a3b8; border-radius: 6px; margin-top: 6px; }
  button { background: #6d28d9; color: #fff; border: none; border-radius: 6px; padding: 9px 16px; font-weight: 600; cursor: pointer; margin-top: 10px; }
</style></head>
<body>
<header>DevPulse Engineering Discussions</header>
<main>
  <div class="thread" id="t1">
    <h3>[RFC-42] Mitigating Tail Latency in Asynchronous Event Pipelines</h3>
    <p style="font-size:13px;color:#475569;">Batching every 50ms introduces bursty renderer queues when headless tabs throttle requestAnimationFrame. Has anyone benchmarked adaptive token-bucket flushing?</p>
    <button id="expand_t1" onclick="document.getElementById('comments_t1').style.display='block'">View 2 Replies</button>
    <div id="comments_t1" style="display:none;margin-top:10px;padding-left:12px;border-left:3px solid #ddd6fe;font-size:13px;">
      <p>@linus_k: Switching to monotonic pagehide flush fixed dropped chunks on reload.</p>
      <p>@mira_s: Confirmed, p99 latency dropped from 41ms to 6ms.</p>
    </div>
  </div>
  <div class="thread" id="composer">
    <h3>Post Technical Follow-Up</h3>
    <label style="font-size:12px;font-weight:600;">Topic Tag</label>
    <select id="topic_tag"><option value="latency">Latency & Queues</option><option value="verification">Verification</option><option value="security">Browser Isolation</option></select>
    <label style="font-size:12px;font-weight:600;display:block;margin-top:10px;">Reply Body</label>
    <textarea id="reply_box" rows="4" placeholder="Write concise engineering analysis..."></textarea>
    <button id="submit_reply" onclick="postReply()">Publish Reply</button>
    <div id="forum_status" data-done="0" style="margin-top:8px;font-size:12px;">Drafting mode.</div>
  </div>
</main>
<script>
  function postReply() {
    const txt = document.getElementById('reply_box').value.trim();
    const st = document.getElementById('forum_status');
    if (txt.length >= 8) { st.dataset.done = '1'; st.textContent = 'PUBLISHED:' + txt.length; }
  }
</script></body></html>""",
    "/analytics": """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>QuantDesk — Telemetry Triage Console</title>
<style>
  body { font-family: -apple-system, Inter, Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  header { background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 14px 32px; font-weight: 700; color: #b45309; }
  main { max-width: 960px; margin: 20px auto; padding: 0 20px; }
  .card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  th, td { border-bottom: 1px solid #e2e8f0; padding: 9px; text-align: left; }
  tr.flagged { background: #fef3c7; }
  button { background: #b45309; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; font-weight: 600; cursor: pointer; }
</style></head>
<body>
<header>QuantDesk Anomaly Triage Console</header>
<main>
  <section class="card">
    <div style="display:flex;gap:14px;align-items:center;">
      <label style="font-size:13px;font-weight:600;">Region:</label>
      <select id="region_sel" onchange="filterRows()"><option value="ALL">All Clusters</option><option value="US-EAST">US-EAST</option><option value="EU-WEST">EU-WEST</option></select>
      <button id="sort_err" onclick="highlightTop()">Highlight Peak Drift</button>
    </div>
    <table id="metrics_tbl">
      <thead><tr><th>Cluster</th><th>Service</th><th>Drift Score</th><th>Action</th></tr></thead>
      <tbody>
        <tr data-reg="US-EAST"><td>US-EAST</td><td>auth-gateway</td><td>0.14</td><td><button id="ack_1" onclick="ackRow('auth-gateway')">Acknowledge</button></td></tr>
        <tr data-reg="EU-WEST" id="peak_row"><td>EU-WEST</td><td>checkout-worker</td><td>0.89</td><td><button id="ack_2" onclick="ackRow('checkout-worker')">Acknowledge</button></td></tr>
        <tr data-reg="US-EAST"><td>US-EAST</td><td>search-indexer</td><td>0.31</td><td><button id="ack_3" onclick="ackRow('search-indexer')">Acknowledge</button></td></tr>
      </tbody>
    </table>
  </section>
  <section class="card">
    <label for="incident_note" style="font-size:13px;font-weight:600;">Incident Resolution Note</label>
    <input id="incident_note" style="width:100%;box-sizing:border-box;padding:8px;margin:8px 0;border:1px solid #94a3b8;border-radius:6px;" placeholder="Root cause note...">
    <button id="close_incident" onclick="closeInc()">Submit Triage Report</button>
    <div id="triage_status" data-done="0" style="margin-top:8px;font-size:12px;">Open incident.</div>
  </section>
</main>
<script>
  let acked = '';
  function filterRows() {
    const r = document.getElementById('region_sel').value;
    document.querySelectorAll('#metrics_tbl tbody tr').forEach(tr => {
      tr.style.display = (r === 'ALL' || tr.dataset.reg === r) ? '' : 'none';
    });
  }
  function highlightTop() { document.getElementById('peak_row').classList.add('flagged'); }
  function ackRow(svc) { acked = svc; document.getElementById('triage_status').textContent = 'ACKED:' + svc; }
  function closeInc() {
    const n = document.getElementById('incident_note').value.trim();
    const st = document.getElementById('triage_status');
    if (acked && n) { st.dataset.done = '1'; st.textContent = 'RESOLVED:' + acked; }
  }
</script></body></html>""",
}


class _ArenaHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        html = PAGES.get(path)
        if html is None:
            self.send_response(404)
            self.end_headers()
            return
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class LocalArenaServer:
    """Context-managed loopback server hosting the 4 CADENCE-Arena interactive web apps."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._server = ThreadingHTTPServer((host, port), _ArenaHandler)
        self.host, self.port = self._server.server_address[:2]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> LocalArenaServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
