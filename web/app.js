/* Нейра — клиент. Никаких библиотек: только fetch + разбор SSE руками. */

const $ = (s) => document.querySelector(s);
const messages = $('#messages');
const input = $('#input');
const composer = $('#composer');
const sendBtn = $('#send');
const statusPill = $('#statusPill');
let busy = false;

/* ───────────────────────────── статистика модели */
async function loadStats() {
  try {
    const s = await (await fetch('/api/stats')).json();
    const fmt = (n) => n.toLocaleString('ru-RU');
    $('#s-params').textContent = fmt(s.params) || '—';
    $('#s-layers').textContent = s.layers || '—';
    $('#s-heads').textContent = s.heads || '—';
    $('#s-ctx').textContent = s.ctx ? s.ctx + ' ток.' : '—';
    $('#s-vocab').textContent = fmt(s.vocab) + ' ток.';
    $('#s-dmodel').textContent = s.d_model || '—';
    $('#s-steps').textContent = fmt(s.steps);
    $('#s-val').textContent = s.val_loss || '—';
    $('#s-corpus').textContent = s.corpus_mb ? s.corpus_mb + ' МБ' : '—';
    $('#s-kb').textContent = fmt(s.kb_docs) + ' фр.';
    statusPill.innerHTML = `<i class="dot"></i> ${s.lm_ready ? 'модель на связи' : 'модель обучается'} · шаг ${fmt(s.steps)}`;
    drawChart(s.loss_curve || []);
  } catch (e) {
    statusPill.innerHTML = '<i class="dot"></i> нет связи с сервером';
  }
}

function drawChart(curve) {
  const cv = $('#chart');
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 260, h = 90;
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  if (curve.length < 2) {
    ctx.fillStyle = '#5f6b83';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText('лог появится после первых шагов', 8, 46);
    return;
  }
  const ys = curve.map((p) => p.loss);
  const min = Math.min(...ys), max = Math.max(...ys);
  const pad = 6;
  const x = (i) => pad + (i / (curve.length - 1)) * (w - pad * 2);
  const y = (v) => h - pad - ((v - min) / Math.max(max - min, 1e-6)) * (h - pad * 2);

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, 'rgba(61, 218, 215, 0.35)');
  grad.addColorStop(1, 'rgba(61, 218, 215, 0)');
  ctx.beginPath();
  ctx.moveTo(x(0), h);
  curve.forEach((p, i) => ctx.lineTo(x(i), y(p.loss)));
  ctx.lineTo(x(curve.length - 1), h);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  curve.forEach((p, i) => (i ? ctx.lineTo(x(i), y(p.loss)) : ctx.moveTo(x(i), y(p.loss))));
  ctx.strokeStyle = '#3ddad7';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.fillStyle = '#7c8cff';
  ctx.beginPath();
  ctx.arc(x(curve.length - 1), y(ys[ys.length - 1]), 2.6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#5f6b83';
  ctx.font = '10px ui-monospace, monospace';
  ctx.fillText(max.toFixed(2), 4, 11);
  ctx.fillText(min.toFixed(2), 4, h - 2);
}

/* ───────────────────────────── сообщения */
function el(tag, cls, html) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html !== undefined) n.innerHTML = html;
  return n;
}

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function render(text) {
  return esc(text)
    .split(/\n{2,}/)
    .map((p) => `<p>${p.replace(/\n/g, '<br>')}</p>`)
    .join('');
}

function addUser(text) {
  const m = el('div', 'msg user');
  m.append(el('div', 'avatar', 'ты'), el('div', 'bubble', render(text)));
  messages.append(m);
  scroll();
}

function addBot() {
  const m = el('div', 'msg bot');
  const bubble = el('div', 'bubble');
  bubble.innerHTML = '<div class="typing"><i></i><i></i><i></i></div>';
  m.append(el('div', 'avatar', 'Н'), bubble);
  messages.append(m);
  scroll();
  return { root: m, bubble };
}

function metaLine(meta) {
  const src = meta.source || '—';
  const lm = /нейросеть/i.test(src);
  const bits = [`<span class="src ${lm ? 'lm' : ''}">${esc(src)}</span>`];
  if (meta.intent) bits.push(`<span>${esc(meta.intent)}</span>`);
  if (meta.confidence != null) bits.push(`<span>уверенность ${(meta.confidence * 100).toFixed(0)}%</span>`);
  if (meta.ms) bits.push(`<span>${Math.round(meta.ms)} мс</span>`);
  return `<div class="meta">${bits.join('')}</div>`;
}

function scroll() {
  messages.scrollTop = messages.scrollHeight;
}

/* ───────────────────────────── отправка */
async function send(text) {
  if (busy || !text.trim()) return;
  busy = true;
  sendBtn.disabled = true;
  addUser(text);
  input.value = '';
  input.style.height = 'auto';
  const { bubble } = addBot();

  let acc = '';
  let meta = null;
  try {
    const res = await fetch('/api/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ msg: text }),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let first = true;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith('data:')) continue;
        let obj;
        try { obj = JSON.parse(line.slice(5).trim()); } catch { continue; }
        if (obj.error) { bubble.innerHTML = render('⚠️ ' + obj.error); continue; }
        if (obj.meta) { meta = obj.meta; if (!obj.meta.reply) bubble.innerHTML = ''; }
        if (obj.text) {
          acc += obj.text;
          bubble.innerHTML = render(acc);
          bubble.classList.add('cursor');
          if (first) { bubble.querySelectorAll('.meta').forEach((n) => n.remove()); first = false; }
          scroll();
        }
      }
    }
  } catch (e) {
    acc = acc || 'Не получилось получить ответ: сервер недоступен.';
  }

  bubble.classList.remove('cursor');
  if (!acc.trim()) acc = 'Пусто. Попробуй переформулировать.';
  bubble.innerHTML = render(acc) + metaLine(meta || {});
  scroll();
  busy = false;
  sendBtn.disabled = false;
  input.focus();
}

/* ───────────────────────────── события */
composer.addEventListener('submit', (e) => {
  e.preventDefault();
  send(input.value);
});

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send(input.value);
  }
});

input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 140) + 'px';
});

$('#suggest').addEventListener('click', (e) => {
  if (e.target.tagName === 'BUTTON') send(e.target.textContent);
});

$('#panelToggle').addEventListener('click', () => {
  $('#panel').classList.toggle('open');
});

window.addEventListener('resize', () => drawChart(window.__curve || []));

loadStats();
setInterval(loadStats, 20000);
input.focus();
