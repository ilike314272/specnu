// Menu on small screens, and a search over all pages. No other script runs on the site.
'use strict';
(() => {
  const button = document.querySelector('.menu-button');
  button.addEventListener('click', () => {
    const open = document.body.classList.toggle('menu-open');
    button.setAttribute('aria-expanded', String(open));
  });
  document.querySelector('.side').addEventListener('click', e => {
    if (e.target.closest('a')) document.body.classList.remove('menu-open');
  });

  const input = document.querySelector('.search input');
  const list = document.querySelector('.results');
  let index = null, active = -1;

  async function load() {
    if (!index) index = fetch('search.json').then(r => r.json()).catch(() => []);
    return index;
  }

  function snippet(text, words) {
    const low = text.toLowerCase();
    let at = Math.max(0, ...words.map(w => low.indexOf(w)).filter(i => i >= 0).slice(0, 1));
    at = Math.max(0, at - 40);
    return (at ? '…' : '') + text.slice(at, at + 140) + (text.length > at + 140 ? '…' : '');
  }

  function element(tag, text) {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  async function search() {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    list.replaceChildren();
    active = -1;
    if (!words.length) { list.hidden = true; return; }
    const found = (await load()).map(s => {
      const head = s.heading.toLowerCase(), body = s.text.toLowerCase();
      if (!words.every(w => head.includes(w) || body.includes(w))) return null;
      const score = words.reduce((n, w) => n + (head.includes(w) ? 10 : 0) + (body.split(w).length - 1), 0);
      return [score, s];
    }).filter(Boolean).sort((a, b) => b[0] - a[0]).slice(0, 12);
    if (!found.length) {
      list.append(element('li', 'Nothing found.'));
      list.lastChild.className = 'none';
    }
    for (const [, s] of found) {
      const a = element('a');
      a.href = s.page + (s.anchor ? '#' + s.anchor : '');
      a.append(element('strong', s.heading), element('small', s.title + ' · ' + snippet(s.text, words)));
      const li = element('li');
      li.append(a);
      list.append(li);
    }
    list.hidden = false;
  }

  function move(step) {
    const links = [...list.querySelectorAll('a')];
    if (!links.length) return;
    active = (active + step + links.length) % links.length;
    links.forEach((a, i) => a.classList.toggle('active', i === active));
    links[active].scrollIntoView({ block: 'nearest' });
  }

  input.addEventListener('input', search);
  input.addEventListener('focus', load);
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown') { e.preventDefault(); move(1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
    else if (e.key === 'Enter') {
      const links = list.querySelectorAll('a');
      const target = links[Math.max(active, 0)];
      if (target) { location.href = target.href; list.hidden = true; }
    } else if (e.key === 'Escape') { list.hidden = true; input.blur(); }
  });
  document.addEventListener('click', e => { if (!e.target.closest('.search')) list.hidden = true; });
  document.addEventListener('keydown', e => {
    if (e.key === '/' && document.activeElement !== input) { e.preventDefault(); input.focus(); }
  });
  list.addEventListener('click', () => { list.hidden = true; });
})();
