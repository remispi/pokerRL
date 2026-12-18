"use strict";

// ---- helpers ----

const $ = (selector) => document.querySelector(selector);

/** Build an element: h("button.primary", {onclick}, "Deal", child...) */
function h(spec, props, ...children) {
  const [tag, ...classes] = spec.split(".");
  const el = document.createElement(tag || "div");
  el.className = classes.join(" ");
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "style") Object.assign(el.style, value);
    else if (key in el) el[key] = value;
    else el.setAttribute(key, value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function svg(tag, attributes, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
  el.append(...children);
  return el;
}

async function api(url, body) {
  const response = await fetch("/api/" + url, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "something went wrong");
  return data;
}

let toastTimer;
function toast(message) {
  $("#toast").textContent = message;
  $("#toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("#toast").hidden = true; }, 5000);
}

/** Run an async handler and show its errors. */
const guard = (f) => async (...args) => {
  try { return await f(...args); } catch (error) { toast(error.message); }
};

const path = (...parts) => parts.map(encodeURIComponent).join("/");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const number = (x) => Math.round(x).toLocaleString("en-US");
const signed = (x, digits = 0) => (x > 0 ? "+" : x < 0 ? "−" : "") +
  Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const chips = (x) => x.toLocaleString("en-US", { maximumFractionDigits: 2 });
const compact = (x) => Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(x);
const duration = (s) => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min`
  : `${(s / 3600).toFixed(1)} h`;

function showTip(event, ...content) {
  const tip = $("#tip");
  tip.replaceChildren(...content);
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(event.clientX + 14, innerWidth - box.width - 8)) + "px";
  tip.style.top = Math.max(8, event.clientY - box.height - 12) + "px";
}
const hideTip = () => { $("#tip").hidden = true; };

// ---- the poker table ----

const SUITS = { c: ["♣", "clubs"], d: ["♦", "diamonds"], h: ["♥", "hearts"], s: ["♠", "spades"] };
const STREETS = { 0: "Preflop", 3: "Flop", 4: "Turn", 5: "River" };
const pairs = (text) => (text || "").match(/../g) || [];

function card(text) {
  if (text === "??") return h(".card.back", { title: "hidden card" });
  if (!text) return h(".card.empty");
  const [symbol, name] = SUITS[text[1]];
  const rank = text[0] === "T" ? "10" : text[0];
  return h(".card" + ("dh".includes(text[1]) ? ".red" : ""), { title: `${rank} of ${name}` },
    h("span", {}, rank), h("span", {}, symbol));
}

/** Draw a table state. names[p] labels seat p; seat 0 sits at the bottom. */
function drawTable(s, names) {
  const n = s.stacks.length;
  const crowded = n > 4 || s.boards.length > 2 || s.holes[0].length > 4;
  const table = h(".table" + (crowded ? ".crowded" : ""),
    { role: "img", "aria-label": `Pot ${s.pot}, board ${s.boards.join(" and ") || "empty"}` }, h(".felt"));
  const boards = s.boards.map((b) => h(".cards", {}, Array.from({ length: 5 }, (_, i) => card(pairs(b)[i]))));
  table.append(h(".middle", {}, boards, h("div", {}, `Pot ${chips(s.pot)}`)));
  for (let p = 0; p < n; p++) {
    const angle = Math.PI / 2 + (2 * Math.PI * p) / n;
    const x = Math.cos(angle), y = Math.sin(angle), status = s.status[p];
    const note = status === "folded" || status === "all-in" ? ` · ${status}` : "";
    table.append(h(".seat" + (s.seat === p ? ".turn" : "") + (status === "folded" ? ".folded" : ""),
      { style: { left: 50 + 43 * x + "%", top: 50 + 37 * y + "%" } },
      h(".cards", {}, pairs(s.holes[p]).map(card)),
      h(".plate", {},
        h("div", {}, names[p], " ", s.button === p && h("span.dealer", { title: "button" }, "D")),
        h(".muted", {}, chips(s.stacks[p]) + (s.done ? ` (${signed(s.rewards[p])})` : note)))));
    if (s.bets[p] && !s.done) {
      table.append(h(".bet", { style: { left: 50 + 24 * x + "%", top: 50 + (n === 2 ? 15.5 : 17) * y + "%" } },
        chips(s.bets[p])));
    }
  }
  return table;
}

function drawOptions(step) {
  if (!step.options) {
    return h("p.muted", {}, step.action ? "Probabilities are only recorded for the agent's own decisions." : "");
  }
  return h("div", {}, step.options.map((o) => h(".option" + (o.label === step.action ? ".chosen" : ""), {},
    h("span", {}, o.label), h(".bar", {}, h("i", { style: { width: o.prob * 100 + "%" } })),
    h("span", {}, Math.round(o.prob * 100) + "%"))));
}

/** Step through a recorded hand. */
function replayer(steps, names) {
  let at = 0, timer = null;
  const stage = h("div"), caption = h("h2", { style: { marginTop: "16px" }, "aria-live": "polite" });
  const choices = h("div", { style: { minHeight: "170px" } });
  const slider = h("input", { type: "range", min: 0, max: steps.length - 1, "aria-label": "Step",
    style: { flex: "1" }, oninput: () => { stop(); go(+slider.value); } });
  const play = h("button", { onclick: () => { timer ? stop() : start(); } }, "Play");
  function stop() { clearInterval(timer); timer = null; play.textContent = "Play"; }
  function start() {
    if (at === steps.length - 1) go(0);
    play.textContent = "Pause";
    timer = setInterval(() => {
      if (at >= steps.length - 1 || !stage.isConnected) stop();
      else go(at + 1);
    }, 1300);
  }
  function go(i) {
    at = Math.max(0, Math.min(steps.length - 1, i));
    slider.value = at;
    const s = steps[at];
    stage.replaceChildren(drawTable(s, names));
    caption.textContent = s.done
      ? "Result: " + names.map((name, p) => `${name} ${signed(s.rewards[p])}`).join(", ")
      : `${names[s.seat]}: ${s.action}`;
    choices.replaceChildren(drawOptions(s));
  }
  go(0);
  return h("div", {}, stage,
    h(".row", {},
      h("button", { onclick: () => { stop(); go(at - 1); }, "aria-label": "Previous step" }, "←"), play,
      h("button", { onclick: () => { stop(); go(at + 1); }, "aria-label": "Next step" }, "→"), slider),
    caption, choices);
}

// ---- state ----

const app = { tab: "play", run: null, data: null, milestone: null, game: null };

async function loadRuns() {
  const runs = await api("runs");
  if (!runs.some((r) => r.name === app.run)) app.run = runs[0]?.name ?? null;
  $("#run").replaceChildren(...runs.map((r) => h("option", { value: r.name, selected: r.name === app.run },
    r.name + (r.running ? " (training)" : ""))));
  $(".run").hidden = !runs.length;
}

async function loadRun() {
  app.data = app.run ? await api(path("runs", app.run)) : null;
}

const seatNames = (n, first, other) =>
  [first, ...Array.from({ length: n - 1 }, (_, i) => n === 2 ? other : `${other} ${i + 1}`)];

function nothingYet() {
  return h(".panel", {}, h("h2", {}, "No agent yet"),
    h("p", {}, "Train one first. Its first milestone appears within a minute."),
    h("button.primary", { onclick: () => show("training") }, "Go to training"));
}

// ---- play ----

/** A live game: the table, the buttons for the person in seat 0, the log and the score. */
function gameArea(names, { afterHand, locks = [] }) {
  const stage = h("div"), controls = h(".controls"), log = h("ol.log");
  const score = h("div", {}, h("p.muted", {}, "No hands played yet."));
  let busy = false, street = null;

  function note(text, kind = "li") {
    log.append(h(kind, {}, text));
    log.scrollTop = log.scrollHeight;
  }

  async function showReply(reply, fresh) {
    if (fresh) { log.replaceChildren(); street = null; }
    for (const s of reply.steps) {
      const here = STREETS[(s.boards[0] ?? "").length / 2] ?? `Street ${s.street + 1}`;
      if (here !== street) note(here, "li.street");
      street = here;
      if (s.seat !== 0) {
        stage.replaceChildren(drawTable(s, names));
        controls.replaceChildren(h("p.muted", {}, `${names[s.seat]} is thinking…`));
        await wait(500);
      }
      note(`${names[s.seat]}: ${s.action}`);
    }
    const s = reply.now;
    stage.replaceChildren(drawTable(s, names));
    if (s.done) {
      const won = s.rewards[0];
      const lost = won < 0, you = names[0] === "You";
      note(h("strong", {}, won ? `${names[0]} ${lost ? (you ? "lose" : "loses") : (you ? "win" : "wins")} ${number(Math.abs(won))}`
        : "Break even"));
    }
    if (reply.hands) {
      score.replaceChildren(h(".tiles", {},
        h("div", {}, h(".muted", {}, "Result"), h(".big", {}, `${signed(reply.net, 1)} BB`)),
        h("div", {}, h(".muted", {}, "Hands"), h(".big", {}, number(reply.hands)))));
    }
    controls.replaceChildren(s.done ? afterHand() : yourMove(reply));
  }

  const send = guard(async (url, body, fresh) => {
    if (busy) return;
    busy = true;
    const inputs = [...controls.querySelectorAll("button, input"), ...locks];
    inputs.forEach((b) => { b.disabled = true; });
    try {
      const reply = await api(url, body);
      if (reply.game) app.game = reply.game;
      await showReply(reply, fresh);
    } finally {
      inputs.forEach((b) => { b.disabled = false; });
      busy = false;
    }
  });
  const act = (kind, amount = 0) => send(path("games", app.game, "act"), { kind, amount }, false);

  function yourMove({ legal, now }) {
    const buttons = [];
    if (legal.can_fold) buttons.push(h("button", { onclick: () => act("fold") }, "Fold"));
    buttons.push(h("button", { onclick: () => act("call") },
      legal.to_call ? `Call ${number(legal.to_call)}` : "Check"));
    if (!legal.max_raise_to) return h(".row", {}, buttons);
    const { min_raise_to: lo, max_raise_to: hi } = legal, facing = Math.max(...now.bets);
    const clamp = (x) => Math.max(lo, Math.min(hi, Math.round(x)));
    const slider = h("input", { type: "range", min: lo, max: hi, value: lo, "aria-label": "Bet size" });
    const box = h("input", { type: "number", min: lo, max: hi, value: lo, "aria-label": "Bet amount",
      style: { width: "100px" } });
    const go = h("button.primary", { onclick: () => act("raise", clamp(+box.value)) });
    const set = (x, typing) => {
      const value = clamp(x);
      slider.value = value;
      if (!typing) box.value = value;
      go.textContent = value === now.bets[0] + now.stacks[0] ? `All-in ${number(value)}`
        : `${facing ? "Raise to" : "Bet"} ${number(value)}`;
    };
    slider.addEventListener("input", () => set(+slider.value));
    box.addEventListener("input", () => set(+box.value, true));
    box.addEventListener("change", () => set(+box.value));
    set(lo);
    const ofPot = (f) => facing + f * (now.pot + legal.to_call);
    const sizes = [["Min", lo], ["½ pot", ofPot(0.5)], ["Pot", ofPot(1)], ["Max", hi]];
    return h("div", {}, h(".row", {}, buttons, go),
      lo < hi && h(".row", { style: { marginTop: "12px" } }, slider, box,
        sizes.map(([name, x]) => h("button", { onclick: () => set(x) }, name))));
  }

  return { stage, controls, log, score, send };
}

function viewPlay() {
  const milestones = app.data?.milestones ?? [];
  if (!milestones.length) return nothingYet();
  const rules = app.data.config.rules, n = rules.num_players;
  const names = seatNames(n, "You", "Agent");
  const begin = () => send("games", { run: app.run, milestone: select.value }, true);
  const select = h("select", { onchange: begin, "aria-label": "Opponent" },
    [...milestones].reverse().map((m) => h("option", { value: m.id }, m.title)));
  const afterHand = () => h(".row", {},
    h("button.primary", { onclick: () => send(path("games", app.game, "deal"), {}, true) }, "Next hand"),
    h("button", { onclick: guard(async () => {
      const { steps } = await api(path("games", app.game, "review"));
      stage.replaceChildren(replayer(steps, names));
    }) }, "Review with the agent's cards"));
  const { stage, controls, log, score, send } = gameArea(names, { afterHand, locks: [select] });
  controls.append(h("p.muted", {}, "Pick an opponent and deal. Earlier milestones are weaker."),
    h("button.primary", { onclick: begin }, "Deal me in"));
  const nobody = Array(n).fill(0), start = rules.starting_stack;
  stage.append(drawTable({ stacks: nobody.map((_, p) => Array.isArray(start) ? start[p] : start),
    holes: nobody.map(() => ""), boards: [], bets: nobody, status: nobody.map(() => "live"), pot: 0,
    seat: -1, button: -1, done: false }, names));
  return h(".split", {},
    h(".panel", {}, stage, controls),
    h(".stack", {},
      h(".panel", {}, h("h2", {}, "Opponent"), select,
        h("p.muted", { style: { margin: "10px 0 0" } },
          `${n} players, blinds ${rules.small_blind}/${rules.big_blind}. Stacks start fresh each hand.`)),
      h(".panel", {}, h("h2", {}, "Session"), score),
      h(".panel", {}, h("h2", {}, "This hand"), log)));
}

// ---- advice ----

const emptyHand = () => ({ hole: [], board: [], moves: [], button: 0 });

/** Describe a hand move by move; the agent says what it would do whenever it is your turn. */
function viewAdvice() {
  const milestones = app.data?.milestones ?? [];
  if (!milestones.length) return nothingYet();
  const rules = app.data.config.rules, n = rules.num_players;
  if (rules.boards > 1 || rules.start_street || !rules.big_blind) {
    return h(".panel", {}, h("p", {}, "Advice only works for games with blinds and one board."));
  }
  const names = seatNames(n, "You", "Opponent"), trained = [].concat(rules.starting_stack);
  if (app.advice?.run !== app.run) {
    app.advice = { run: app.run, ...emptyHand(), blind: rules.big_blind,
      stacks: names.map((_, p) => trained[p] ?? trained[0]) };
  }
  const a = app.advice;
  const scale = () => a.blind / rules.big_blind;  // the person's chips per agent chip
  const mine = (x) => Math.round(x * scale() * 100) / 100;
  const theirs = (x) => Math.round(x / scale());
  let limit = 0, request = 0;

  const stage = h("div"), answer = h("div", { "aria-live": "polite" }), slots = h(".row"), picker = h(".picker");
  const log = h("ol.log");
  const boardSize = rules.board_cards.reduce((x, y) => x + y, 0);

  const card52 = new Map();
  const ranks = [..."23456789TJQKA"].filter((r) => "23456789TJQKA".indexOf(r) >= "23456789TJQKA".indexOf(rules.lowest_rank)).reverse();
  for (const suit of "shdc") {
    for (const rank of ranks) {
      const [symbol, name] = SUITS[suit], text = rank === "T" ? "10" : rank;
      const b = h("button" + ("dh".includes(suit) ? ".red" : ""), { "aria-label": `${text} of ${name}`,
        onclick: () => {
          if (a.hole.length < rules.hole_cards) a.hole.push(rank + suit);
          else if (a.board.length < limit) a.board.push(rank + suit);
          update();
        } }, h("div", {}, text), h("div", {}, symbol));
      card52.set(rank + suit, b);
      picker.append(b);
    }
  }
  picker.style.gridTemplateColumns = `repeat(${ranks.length}, 1fr)`;

  function drawCards() {
    const slot = (list, i, active) => list[i]
      ? h("button.slot", { title: "Remove this card", "aria-label": `Remove ${list[i]}`,
        onclick: () => { list.splice(i, 1); update(); } }, card(list[i]))
      : h(".slot" + (active ? ".active" : ""), {}, card(""));
    const holeDone = a.hole.length === rules.hole_cards;
    slots.replaceChildren(
      h("div", {}, h(".muted", {}, "Your cards"), h(".cards", {}, Array.from({ length: rules.hole_cards },
        (_, i) => slot(a.hole, i, i === a.hole.length)))),
      h("div", {}, h(".muted", {}, "Board"), h(".cards", {}, Array.from({ length: boardSize },
        (_, i) => slot(a.board, i, holeDone && i >= a.board.length && i < limit)))));
    const full = holeDone && a.board.length >= limit;
    for (const [name, b] of card52) b.disabled = full || a.hole.includes(name) || a.board.includes(name);
  }

  const label = (o) => o.kind === "fold" ? "Fold" : o.kind === "call" ? (o.amount ? `Call ${chips(mine(o.amount))}` : "Check")
    : o.allIn ? `All-in ${chips(mine(o.amount))}` : `${o.facing ? "Raise to" : "Bet"} ${chips(mine(o.amount))}`;

  function moveButtons({ legal, now }) {
    const facing = Math.max(...now.bets), seat = now.seat;
    const move = (kind, amount) => {
      a.moves.push({ kind, amount, text: `${names[seat]}: ${label({ kind, amount, facing,
        allIn: amount === now.bets[seat] + now.stacks[seat] }).toLowerCase()}` });
      update();
    };
    const buttons = [legal.can_fold && h("button", { onclick: () => move("fold", 0) }, "Fold"),
      h("button", { onclick: () => move("call", legal.to_call) }, label({ kind: "call", amount: legal.to_call }))];
    if (!legal.max_raise_to) return h(".row", {}, buttons);
    const lo = legal.min_raise_to, hi = legal.max_raise_to;
    const box = h("input", { type: "number", step: "any", value: mine(lo), required: true,
      "aria-label": "Total bet", style: { width: "110px" } });
    return h(".row", {}, buttons, h("form.row", { onsubmit: (event) => {
      event.preventDefault();
      const amount = theirs(+box.value);
      if (amount < lo || amount > hi) toast(`Here that must be from ${chips(mine(lo))} to ${chips(mine(hi))} in total.`);
      else move("raise", amount);
    } }, h("button", { type: "submit" }, facing ? "Raise to" : "Bet"), box),
    lo < hi && h("button", { onclick: () => move("raise", hi) },
      (hi === now.bets[seat] + now.stacks[seat] ? "All-in " : "Maximum ") + chips(mine(hi))));
  }

  function decision(reply) {
    const { now, options } = reply, facing = Math.max(...now.bets);
    const shown = options.map((o) => ({ ...o, label: label({ ...o, facing,
      allIn: o.amount === now.bets[0] + now.stacks[0] }) })).sort((x, y) => y.prob - x.prob);
    const best = shown[0];
    const strange = a.stacks.some((s, p) => Math.abs(theirs(s) / (trained[p] ?? trained[0]) - 1) > 0.2);
    return [h(".muted", {}, "The agent's most likely move"), h(".big", {}, best.label),
      h("p.muted", {}, best.prob > 0.95 ? "It almost always does this here."
        : `It mixes its play: it does this ${Math.round(best.prob * 100)}% of the time.`),
      strange && h("p", { role: "note" }, "⚠ The agent only trained with stacks of " +
        `${chips(trained[0] / rules.big_blind)} big blinds, so treat this as a guess.`) || "",
      drawOptions({ options: shown, action: best.label }),
      h("h2", { style: { marginTop: "16px" } }, "What did you do?"), moveButtons(reply)];
  }

  async function update() {
    const mineRequest = ++request;
    log.replaceChildren(...a.moves.map((m) => h("li", {}, m.text)));
    undo.disabled = !a.moves.length;
    drawCards();
    if (a.hole.length < rules.hole_cards) {
      stage.replaceChildren(drawTable({ stacks: a.stacks, holes: names.map((_, p) => p ? "" : a.hole.join("")),
        boards: [], bets: a.stacks.map(() => 0), status: a.stacks.map(() => "live"), pot: 0, seat: -1,
        button: a.button, done: false }, names));
      answer.replaceChildren(h("p", {}, `Choose your ${rules.hole_cards} cards to start.`));
      return;
    }
    try {
      const reply = await api("advice", { run: app.run, milestone: select.value, hole: a.hole.join(""),
        board: a.board.join(""), button: a.button, stacks: a.stacks.map(theirs),
        actions: a.moves.map(({ kind, amount }) => ({ kind, amount })) });
      if (mineRequest !== request) return;
      const { now, need } = reply, seen = (now.boards[0] ?? "").length / 2;
      a.board.length = Math.min(a.board.length, seen);  // after undoing moves
      limit = seen + need;
      drawCards();
      stage.replaceChildren(drawTable({ ...now, done: false, pot: mine(now.pot), bets: now.bets.map(mine),
        stacks: now.stacks.map(mine) }, names));
      answer.replaceChildren(...(now.done ? [h("p", {}, "The betting is over. Undo a move or start a new hand.")]
        : need ? [h("p", {}, `Now choose ${need === 1 ? "the next board card" : `${need} board cards`}.`)]
          : now.seat === 0 ? decision(reply)
            : [h("h2", {}, `What did ${n === 2 ? "your opponent" : names[now.seat]} do?`), moveButtons(reply)]));
    } catch (error) {
      if (mineRequest === request) answer.replaceChildren(h("p", { role: "alert" }, `⚠ ${error.message}`));
    }
  }

  const restart = () => { a.moves = []; a.board = []; limit = 0; update(); };
  const field = (text, value, set) => h("label.field", {}, text, h("input", { type: "number", min: 0, step: "any", value,
    onchange: (event) => {
      if (!(+event.target.value > 0)) { toast("Enter a number above zero."); event.target.value = value; return; }
      value = +event.target.value;
      set(value);
      restart();
    } }));
  const select = h("select", { "aria-label": "Agent", onchange: () => update() },
    [...milestones].reverse().map((m) => h("option", { value: m.id }, m.title)));
  const undo = h("button", { onclick: () => { a.moves.pop(); update(); } }, "Undo");
  const blinds = h("p.muted", { style: { margin: 0 } });
  const showBlinds = () => { blinds.textContent = `Blinds ${chips(mine(rules.small_blind))}/${chips(a.blind)}` +
    `${rules.ante ? `, ante ${chips(mine(rules.ante))}` : ""}. Changing anything here restarts the betting.`; };
  showBlinds();
  update();
  return h(".split", {},
    h(".panel", {}, stage, answer),
    h(".stack", {},
      h(".panel", {}, h("h2", {}, "Cards"), slots, picker),
      h(".panel", {}, h("h2", {}, "Moves so far"), log, h(".row", { style: { marginTop: "10px" } }, undo,
        h("button", { onclick: () => { Object.assign(a, emptyHand(), { button: a.button }); restart(); } }, "New hand"))),
      h(".panel.fields", {}, h("h2", {}, "Game"), h("label.field", {}, "Agent", select),
        h("label.field", {}, "Dealer button", h("select", { onchange: (e) => { a.button = +e.target.value; restart(); } },
          names.map((name, p) => h("option", { value: p, selected: p === a.button }, name)))),
        field("Big blind", a.blind, (x) => {  // keep the stacks the same size in big blinds
          a.stacks = a.stacks.map((s) => Math.round((s * x / a.blind) * 100) / 100);
          a.blind = x;
          setTimeout(() => show("advice"));
        }),
        a.stacks.map((s, p) => field(p ? `${names[p]}'s stack` : "Your stack", s, (x) => { a.stacks[p] = x; })),
        blinds),
      h("p.muted", {}, "For studying hands away from the table. Poker sites ban this kind of help during a game.")));
}

// ---- screen reader ----

function viewScreen() {
  const milestones = app.data?.milestones ?? [];
  if (!app.screen) {
    app.screen = { target: "monitor:1", model: "", milestone: milestones.at(-1)?.id ?? "",
      bigBlind: "", status: null, result: null, seq: 0 };
  }
  const s = app.screen;
  if (milestones.length && !milestones.some((m) => m.id === s.milestone)) s.milestone = milestones.at(-1).id;
  if (!milestones.length) s.milestone = "";

  const targetSel = h("select", { "aria-label": "Screen target",
    onchange: (e) => { s.target = e.target.value; } });
  const modelSel = h("select", { "aria-label": "Vision model",
    onchange: (e) => { s.model = e.target.value; } });
  const agentSel = h("select", { "aria-label": "Agent",
    onchange: (e) => { s.milestone = e.target.value; } },
  h("option", { value: "", selected: !s.milestone }, "None (comprehend only)"),
  [...milestones].reverse().map((m) => h("option", { value: m.id, selected: m.id === s.milestone }, m.title)));
  const bbInput = h("input", { type: "number", min: 0, step: "any", placeholder: "Auto",
    value: s.bigBlind, style: { width: "90px" }, oninput: (e) => { s.bigBlind = e.target.value; } });

  const statusBox = h("div"), output = h("div"), side = h(".stack");
  const captureBtn = h("button.primary", { onclick: () => analyze({}), title: "Shortcut: Alt+S" },
    "Capture screen (Alt+S)");
  const fileInput = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => {
    const file = fileInput.files?.[0];
    if (file) readFile(file);
    fileInput.value = "";
  } });
  const drop = h(".dropzone", {
    onclick: () => fileInput.click(),
    ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (e) => {
      e.preventDefault();
      drop.classList.remove("over");
      const file = e.dataTransfer?.files?.[0];
      if (file) readFile(file);
    },
  }, "Click to upload a screenshot, drop an image here, or press Ctrl+V to paste");

  function readFile(file) {
    const reader = new FileReader();
    reader.onload = () => analyze({ image: reader.result });
    reader.readAsDataURL(file);
  }

  function populateStatus(st) {
    s.status = st;
    const targets = [
      ...st.monitors.map((m) => [`monitor:${m.id}`,
        m.id === 0 ? `All monitors (${m.width}×${m.height})` : `Monitor ${m.id} (${m.width}×${m.height})`]),
      ...st.windows.map((w) => [`hwnd:${w.hwnd}`,
        `Window: ${w.title.length > 52 ? w.title.slice(0, 51) + "…" : w.title}`]),
    ];
    if (!targets.some(([v]) => v === s.target)) s.target = targets[0]?.[0] ?? "monitor:1";
    targetSel.replaceChildren(...targets.map(([v, label]) =>
      h("option", { value: v, selected: v === s.target }, label)));

    const models = st.models || [];
    if (!models.some((m) => m.name === s.model)) s.model = st.selected_model || models[0]?.name || "";
    modelSel.replaceChildren(...(models.length
      ? models.map((m) => h("option", { value: m.name, selected: m.name === s.model },
        m.name + (m.vision ? "" : " (text?)")))
      : [h("option", { value: "" }, "No Ollama models")]));

    if (!st.ollama_ok) {
      statusBox.replaceChildren(h(".notice", { role: "note" },
        `⚠ ${st.error} Local Ollama runs offline at ${st.host}.`));
    } else if (!st.selected_model) {
      statusBox.replaceChildren(h(".notice", { role: "note" },
        "⚠ Local Ollama is running, but no vision model was recognized. Run ",
        h("code", {}, "ollama pull qwen2.5vl"), " or pick an installed model above."));
    } else {
      statusBox.replaceChildren();
    }
  }

  function loadIntoAdvice(prefill) {
    if (!app.data?.config?.rules) return;
    const rules = app.data.config.rules;
    const hole = (prefill.hole || "").match(/../g) || [];
    const board = (prefill.board || "").match(/../g) || [];
    app.advice = {
      run: app.run,
      hole: hole.slice(0, rules.hole_cards),
      board: board.slice(0, rules.board_cards.reduce((a, b) => a + b, 0)),
      moves: [],
      button: Math.min(prefill.button || 0, rules.num_players - 1),
      blind: prefill.blind > 0 ? prefill.blind : rules.big_blind,
      stacks: Array.from({ length: rules.num_players }, (_, p) => prefill.stacks?.[p] || rules.starting_stack),
    };
    show("advice");
  }

  function renderResult(res) {
    if (!res) {
      output.replaceChildren(
        h("h2", {}, "How screen reading works"),
        h("p.muted", {},
          "1. Capture a monitor or window (Alt+S), upload a file, or paste a screenshot (Ctrl+V)."),
        h("p.muted", {},
          "2. A local Ollama vision model reads the cards, seats, stacks, bets, pot, dealer button, and acting player without leaving your computer."),
        h("p.muted", {},
          "3. pokerRL computes exact hand strength, draws, raw equity, pot odds, SPR, and optional agent advice from the snapshot. For studying hands away from the table."));
      side.replaceChildren(hotkeyPanel());
      return;
    }
    const { reading, comprehension: c, image } = res;
    const adv = c.agent_advice || {};
    const blocks = [];
    if (c.is_poker_table) {
      const m = c.metrics;
      const tile = (k, v) => h("div", {}, h(".muted", {}, k), h(".big", { style: { fontSize: "20px" } }, v));
      blocks.push(
        h("h2", {}, c.headline),
        h("p", {}, c.summary),
        h(".tiles", { style: { marginBottom: "14px" } },
          tile("Position", m.hero_position),
          tile("Pot", m.pot_bb != null ? `${chips(m.pot)} (${m.pot_bb} BB)` : chips(m.pot)),
          tile("To call", m.to_call > 0 ? `${chips(m.to_call)} (${Math.round(m.pot_odds * 100)}%)` : "Free"),
          tile("SPR", m.spr != null ? String(m.spr) : "–"),
          tile("Raw equity", m.equity != null ? `${Math.round(m.equity * 100)}%` : "–")),
      );
      if (m.board_texture?.length) {
        blocks.push(h("p.muted", {}, `Board texture: ${m.board_texture.join(", ")}`));
      }
      if (adv.available) {
        blocks.push(
          h(".muted", {}, "Agent recommendation (from visual snapshot)"),
          h(".big", { style: { marginBottom: "6px" } }, adv.best.label),
          drawOptions({ options: adv.options, action: adv.best.label }),
          ...(adv.notes || []).map((n) => h("p.muted", { style: { marginTop: "6px" } }, `Note: ${n}`)),
        );
      } else if (adv.reason) {
        blocks.push(h("p.muted", {}, `Agent advice: ${adv.reason}`));
      }
      if (c.advice_prefill && milestones.length) {
        blocks.push(h(".row", { style: { marginTop: "12px" } },
          h("button", { onclick: () => loadIntoAdvice(c.advice_prefill) }, "Open in Advice editor")));
      }
      blocks.push(drawTable({
        stacks: reading.seats.map((x) => x.stack ?? 0),
        holes: reading.seats.map((x) => x.seat === 0 ? reading.hero_cards.join("") : x.cards.join("") || "????"),
        boards: [reading.board_cards.join("")],
        bets: reading.seats.map((x) => x.bet ?? 0),
        status: reading.seats.map((x) => x.status),
        pot: reading.pot ?? 0,
        seat: reading.to_act_seat ?? -1,
        button: reading.button_seat ?? -1,
        done: false,
      }, reading.seats.map((x) => x.name)));
    } else {
      blocks.push(h("h2", {}, c.headline), h("p", {}, c.summary));
    }
    if (c.warnings?.length) {
      blocks.push(h("ul.warn", {}, c.warnings.map((w) => h("li", {}, w))));
    }
    blocks.push(h("p.muted", { style: { marginTop: "10px" } },
      `Model: ${reading.model} · Confidence: ${reading.confidence}` +
      (reading.source_hint ? ` · Source: ${reading.source_hint}` : "")));
    if (image) {
      blocks.push(h("img.preview", { src: image, alt: "Captured poker screen" }));
    }
    output.replaceChildren(...blocks);

    const pos = c.metrics?.positions || [];
    side.replaceChildren(
      c.is_poker_table && h(".panel", {}, h("h2", {}, "Detected seats"), h(".scroll", {},
        h("table.data", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Seat"), h("th", {}, "Pos"), h("th.n", {}, "Stack"),
            h("th.n", {}, "Bet"), h("th", {}, "Status"), h("th", {}, "Last"))),
          h("tbody", {}, reading.seats.map((x, i) => h("tr", {},
            h("td", {}, x.name + (i === reading.button_seat ? " (D)" : "")),
            h("td", {}, pos[i] || ""),
            h("td.n", {}, x.stack != null ? chips(x.stack) : "–"),
            h("td.n", {}, x.bet ? chips(x.bet) : "0"),
            h("td", {}, x.status),
            h("td", {}, x.last_action || "–"))))))),
      hotkeyPanel(),
    );
  }

  function hotkeyPanel() {
    const runFlag = app.run ? ` --run ${app.run}` : "";
    const cmd = `python -m poker_agent.screen --hotkey ctrl+alt+s${runFlag} --server ${location.origin}`;
    return h(".panel", {}, h("h2", {}, "Global hotkey"),
      h("p.muted", {}, "To capture from anywhere on Windows even when another window is focused, run:"),
      h("code.cmd", {}, cmd),
      h("p.muted", { style: { margin: "10px 0 0" } },
        "This page updates automatically when the hotkey sends a capture. For studying hands away from the table."));
  }

  const refreshStatus = guard(async () => {
    populateStatus(await api("screen/status"));
  });

  const analyze = guard(async ({ image }) => {
    captureBtn.disabled = true;
    captureBtn.textContent = "Reading screen…";
    try {
      const body = {
        model: modelSel.value || null,
        run: s.milestone ? app.run : null,
        milestone: s.milestone || null,
        big_blind: bbInput.value ? +bbInput.value : null,
      };
      if (image) {
        body.image = image;
      } else {
        const [kind, val] = (targetSel.value || "monitor:1").split(":");
        if (kind === "hwnd") body.hwnd = +val;
        else body.monitor = +val;
      }
      const res = await api("screen/analyze", body);
      s.result = res;
      s.seq = res.seq || 0;
      renderResult(res);
    } finally {
      captureBtn.disabled = false;
      captureBtn.textContent = "Capture screen (Alt+S)";
    }
  });

  const root = h(".split", {},
    h(".stack", {},
      h(".panel", {},
        h("h2", {}, "Read the screen"),
        statusBox,
        h(".row", { style: { marginBottom: "10px" } },
          h("label", {}, "Source ", targetSel),
          h("button", { onclick: refreshStatus }, "Refresh windows")),
        h(".row", { style: { marginBottom: "12px" } },
          h("label", {}, "Vision model ", modelSel),
          h("label", {}, "Agent ", agentSel),
          h("label", {}, "Big blind ", bbInput),
          captureBtn),
        fileInput, drop),
      h(".panel", {}, output)),
    side);

  const onKey = (e) => {
    if (!root.isConnected) { removeEventListener("keydown", onKey); return; }
    if (e.altKey && !e.ctrlKey && e.key.toLowerCase() === "s") {
      e.preventDefault();
      if (!captureBtn.disabled) analyze({});
    }
  };
  const onPaste = (e) => {
    if (!root.isConnected) { removeEventListener("paste", onPaste); return; }
    const item = [...(e.clipboardData?.items || [])].find((x) => x.type.startsWith("image/"));
    const file = item?.getAsFile();
    if (file) { e.preventDefault(); readFile(file); }
  };
  addEventListener("keydown", onKey);
  addEventListener("paste", onPaste);

  const pollLatest = setInterval(async () => {
    if (!root.isConnected) { clearInterval(pollLatest); return; }
    if (document.hidden) return;
    try {
      const { result } = await api("screen/latest");
      if (result && result.seq !== s.seq) {
        s.result = result;
        s.seq = result.seq;
        renderResult(result);
      }
    } catch {}
  }, 2000);

  renderResult(s.result);
  refreshStatus();
  api("screen/latest").then(({ result }) => {
    if (result && result.seq !== s.seq && root.isConnected) {
      s.result = result;
      s.seq = result.seq;
      renderResult(result);
    }
  }).catch(() => {});
  return root;
}

// ---- tests against people ----

const LEVELS = [["beginner", "Beginner", "plays now and then"], ["regular", "Regular", "plays most weeks"],
  ["strong", "Strong", "wins over the long run"]];
const result = (x) => x ? `${signed(x[0])} ± ${number(x[1])}` : "–";

function viewPeople() {
  const root = h(".stack");
  drawPeople(root).catch((error) => toast(error.message));
  return root;
}

async function drawPeople(root) {
  const tests = await api("tests");
  if (!tests.includes(app.test)) app.test = tests[0] ?? null;
  const test = app.test ? await api(path("tests", app.test)) : null;
  root.replaceChildren(...[
    test && testResults(root, test, tests), test && testPlayers(root, test), test && testHands(test),
    newTest(root)].filter(Boolean));
}

function newTest(root) {
  const milestones = app.data?.milestones ?? [];
  if (!milestones.length) return app.test ? null : nothingYet();
  const name = h("input", { type: "text", required: true, maxLength: 60, placeholder: "e.g. friends" });
  const agent = h("select", {}, [...milestones].reverse().map((m) => h("option", { value: m.id }, m.title)));
  const target = h("input", { type: "number", min: 2, max: 1000000, value: 1000, required: true,
    style: { width: "110px" } });
  return h(".panel", {}, h("h2", {}, "Start a new test"),
    h("p.muted", {}, "The agent is frozen when the test starts. No winner is declared for a level before it " +
      "reaches its planned number of hands, because early leads are often luck."),
    h("form.row", { onsubmit: guard(async (event) => {
      event.preventDefault();
      const reply = await api("tests", { name: name.value, run: app.run, milestone: agent.value, target: +target.value });
      app.test = reply.name;
      await drawPeople(root);
    }) }, h("label", {}, "Name ", name), h("label", {}, `Agent from ${app.run} `, agent),
    h("label", {}, "Hands per level ", target), h("button.primary", { type: "submit" }, "Start test")));
}

function testResults(root, test, tests) {
  const verdicts = { players: "Players are ahead", agent: "Agent is ahead", close: "Too close to call" };
  return h(".panel", {},
    h(".row", { style: { marginBottom: "8px" } }, h("h2", { style: { margin: 0, flex: 1 } }, `Results: ${test.name}`),
      tests.length > 1 && h("select", { "aria-label": "Test", onchange: guard(async (event) => {
        app.test = event.target.value;
        await drawPeople(root);
      }) }, tests.map((t) => h("option", { value: t, selected: t === app.test }, t)))),
    h("p.muted", {}, `Big blinds the players win per 100 hands against "${test.title}" from ${test.run}. ` +
      "Below zero, the agent wins. The margin covers luck, not how typical these players are of their level."),
    h(".scroll", {}, h("table.data", {}, h("thead", {}, h("tr", {}, h("th", {}, "Level"), h("th.n", {}, "Players"),
      h("th.n", {}, "Hands"), h("th.n", {}, "Actual"), h("th.n", {}, "Luck removed"), h("th", {}, "Verdict"))),
    h("tbody", {}, test.levels.map((l) => h("tr", {}, h("td", {}, l.title), h("td.n", {}, number(l.players)),
      h("td.n", {}, `${number(l.hands)} of ${number(test.target)}`), h("td.n", {}, result(l.raw)),
      h("td.n", {}, result(l.adjusted)),
      h("td", {}, l.verdict ? verdicts[l.verdict] : h("span.muted", {}, "Needs more hands"))))))));
}

function testPlayers(root, test) {
  const titles = Object.fromEntries(LEVELS);
  const name = h("input", { type: "text", required: true, maxLength: 40, placeholder: "Name or nickname" });
  const level = h("select", { required: true }, h("option", { value: "" }, "Choose…"),
    LEVELS.map(([key, title, hint]) => h("option", { value: key }, `${title}: ${hint}`)));
  const note = h("input", { type: "text", maxLength: 200, placeholder: "Optional" });
  return h(".panel", {}, h("h2", {}, "Players"),
    test.players.length ? h(".scroll", {}, h("table.data", {}, h("thead", {}, h("tr", {}, h("th", {}, "Player"),
      h("th", {}, "Level"), h("th", {}, "Usual stakes"), h("th.n", {}, "Hands"), h("th.n", {}, "Actual"),
      h("th.n", {}, "Luck removed"), h("th", {}, ""))),
    h("tbody", {}, test.players.map((p) => h("tr", {}, h("td", {}, p.name), h("td", {}, titles[p.level]),
      h("td", {}, p.note), h("td.n", {}, number(p.hands)), h("td.n", {}, result(p.raw)),
      h("td.n", {}, result(p.adjusted)),
      h("td", {}, h("button.primary", { onclick: () => playTest(root, test, p) }, "Play"))))))) : "",
    h("form.row", { style: { marginTop: "14px" }, onsubmit: guard(async (event) => {
      event.preventDefault();
      await api(path("tests", test.name, "players"), { name: name.value, level: level.value, note: note.value });
      await drawPeople(root);
    }) }, h("label", {}, "Player ", name), h("label", {}, "Level ", level), h("label", {}, "Usual stakes ", note),
    h("button", { type: "submit" }, "Add player")),
    h("p.muted", { style: { margin: "10px 0 0" } },
      "Choose the level before the first hand; it cannot be changed later. Tell players that they face a bot."));
}

function playTest(root, test, player) {
  const names = seatNames(test.rules.num_players, player.name, "Agent");
  const leave = guard(() => drawPeople(root));
  const game = gameArea(names, {
    afterHand: () => h(".row", {}, h("button.primary", { onclick: () =>
      game.send(path("games", app.game, "deal"), {}, true) }, "Next hand"), h("button", { onclick: leave }, "Stop here")),
  });
  root.replaceChildren(h(".row", {}, h("h2", { style: { margin: 0, flex: 1 } }, `${player.name} in ${test.name}`),
    h("button", { onclick: leave }, "Leave table")),
  h(".split", {}, h(".panel", {}, game.stage, game.controls),
    h(".stack", {}, h(".panel", {}, h("h2", {}, "So far"), game.score,
      h("p.muted", { style: { margin: "10px 0 0" } }, "Every hand counts. If you leave, you come back to the same hand.")),
    h(".panel", {}, h("h2", {}, "This hand"), game.log))));
  game.send(path("tests", test.name, "sit"), { player: player.id }, true);
}

function testHands(test) {
  if (!test.hands.length) return null;
  const names = Object.fromEntries(test.players.map((p) => [p.id, p.name]));
  const who = h("select", { "aria-label": "Player", onchange: draw }, h("option", { value: "" }, "Everyone"),
    test.players.map((p) => h("option", { value: p.id }, p.name)));
  const order = h("select", { "aria-label": "Order", onchange: draw }, h("option", { value: "" }, "Newest first"),
    h("option", { value: "best" }, "Players' best results first"));
  const rows = h("tbody"), viewer = h("div");
  function draw() {
    const hands = test.hands.filter((x) => !who.value || x.player === who.value);
    if (order.value) hands.sort((x, y) => y.adjusted - x.adjusted);
    rows.replaceChildren(...hands.slice(0, 50).map((x) => h("tr", {}, h("td", {}, names[x.player]),
      h("td", {}, new Date(x.time * 1000).toLocaleString()), h("td.n", {}, signed(x.won / test.unit, 1)),
      h("td.n", {}, signed(x.adjusted / test.unit, 1)),
      h("td", {}, h("button", { onclick: guard(async () => {
        const { steps } = await api(path("tests", test.name, "hands", x.id));
        viewer.replaceChildren(replayer(steps, seatNames(steps[0].stacks.length, names[x.player], "Agent")));
        viewer.scrollIntoView({ behavior: "smooth", block: "center" });
      }) }, "Watch")))));
  }
  draw();
  return h(".panel", {}, h("h2", {}, "Hands"),
    h("p.muted", {}, "In big blinds. Replays show the agent's cards, so keep them from anyone still playing."),
    viewer, h(".row", { style: { marginBottom: "8px" } }, who, order),
    h(".scroll", { style: { maxHeight: "360px", overflowY: "auto" } }, h("table.data", {}, h("thead", {}, h("tr", {},
      h("th", {}, "Player"), h("th", {}, "Played"), h("th.n", {}, "Actual"), h("th.n", {}, "Luck removed"),
      h("th", {}, ""))), rows)));
}

// ---- replays ----

function viewReplays() {
  const milestones = app.data?.milestones ?? [];
  if (!milestones.length) return nothingYet();
  let hand = 0, game = null, data = null, request = 0;
  const main = h(".stack"), list = h("ul.milestones");

  function draw() {
    const games = Object.keys(data.games);
    if (!games.includes(game)) game = games[0];
    const hands = data.games[game];
    hand = Math.min(hand, hands.length - 1);
    const n = hands[hand].steps[0].stacks.length;
    const names = game === "against itself" ? Array.from({ length: n }, (_, p) => `Agent ${"ABCDEFGHIJ"[p]}`)
      : seatNames(n, "Agent", "Equity bot");
    main.replaceChildren(
      h(".panel", {}, h("h2", {}, data.title),
        h("p.muted", {}, "Every milestone gets the same cards, so switch milestones to see how the play changes."),
        h(".row", { style: { marginBottom: "8px" } },
          games.map((g) => h("button", { "aria-pressed": String(g === game),
            onclick: () => { game = g; draw(); } }, g[0].toUpperCase() + g.slice(1))),
          h("label", {}, "Hand ", h("select", { onchange: (e) => { hand = +e.target.value; draw(); } },
            hands.map((_, i) => h("option", { value: i, selected: i === hand }, String(i + 1)))))),
        replayer(hands[hand].steps, names)),
      data.opening ? h(".panel", {}, h("h2", {}, "First decision with each starting hand"),
        openingChart(data.opening)) : "");
  }

  const open = guard(async (id) => {
    app.milestone = id;
    list.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
    const mine = ++request;
    const reply = await api(path("runs", app.run, "milestones", id));
    if (mine === request) { data = reply; draw(); }
  });

  list.append(...milestones.map((m) => h("li", {}, h("button", { "data-id": m.id, onclick: () => open(m.id) },
    m.title, h("small", {}, m.hands ? `${number(m.hands)} hands, ${duration(m.seconds)}` : "before training")))));
  open(milestones.some((m) => m.id === app.milestone) ? app.milestone : milestones.at(-1).id);
  return h(".split", {}, main, h(".panel", {}, h("h2", {}, "Milestones"), list));
}

function openingChart({ size, cells }) {
  const grid = h(".grid", { style: { gridTemplateColumns: `repeat(${size}, 1fr)` }, onmouseleave: hideTip });
  for (const [name, fold, call, raise] of cells) {
    const a = raise * 100, b = a + call * 100;
    const text = `raise ${Math.round(a)}%, call ${Math.round(call * 100)}%, fold ${Math.round(fold * 100)}%`;
    grid.append(h(".cell", { role: "img", "aria-label": `${name}: ${text}`, style: {
      background: `linear-gradient(90deg, var(--s2) ${a}%, var(--s1) ${a}% ${b}%, var(--fold) ${b}%)` },
    onmousemove: (e) => showTip(e, h("strong", {}, name), h("div", {}, text)) }, name));
  }
  const legend = [["Raise", "--s2"], ["Call", "--s1"], ["Fold", "--fold"]].map(([name, color]) =>
    h("span", {}, h("i", { style: { background: `var(${color})` } }), name));
  return h("div", {}, h(".legend", {}, legend), grid,
    h("p.muted", { style: { margin: "10px 0 0" } }, "Suited hands are above the diagonal, offsuit below."));
}

// ---- training ----

const BOTS = [["random", "Random bot"], ["caller", "Calling bot"], ["shover", "All-in bot"],
  ["equity", "Equity bot"]];

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count || 1, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const out = [];
  for (let i = Math.ceil(lo / step); i * step <= hi; i++) out.push(i * step);
  return out;
}

/** Line chart with a crosshair. series: [{name, color, points: [[x, y, note]]}] */
function lineChart(series, { zero, format, label }) {
  const width = 720, height = 280, left = 56, right = series.length > 1 ? 96 : 16, top = 12, bottom = 30;
  const all = series.flatMap((s) => s.points);
  if (!all.length) return h("p.muted", {}, "Waiting for the first results.");
  const ys = all.map((p) => p[1]).concat(zero ? [0] : []);
  const maxX = Math.max(...all.map((p) => p[0]), 1);
  const pad = (Math.max(...ys) - Math.min(...ys) || 1) * 0.06;
  const lo = Math.min(...ys) - pad, hi = Math.max(...ys) + pad;
  const X = (x) => left + (x / maxX) * (width - left - right);
  const Y = (y) => top + ((hi - y) / (hi - lo)) * (height - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
  for (const v of ticks(lo, hi, 5)) {
    root.append(svg("line", { x1: left, x2: width - right, y1: Y(v), y2: Y(v), stroke: "var(--grid)" }),
      svg("text", { x: left - 8, y: Y(v) + 4, "text-anchor": "end" }, format(v)));
  }
  for (const v of ticks(0, maxX, 5)) {
    root.append(svg("text", { x: X(v), y: height - 8, "text-anchor": "middle" }, compact(v)));
  }
  if (zero) {
    root.append(svg("line", { x1: left, x2: width - right, y1: Y(0), y2: Y(0), stroke: "var(--muted)",
      "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  }
  const labels = [];
  for (const s of series) {
    if (!s.points.length) continue;
    root.append(svg("polyline", { points: s.points.map((p) => `${X(p[0])},${Y(p[1])}`).join(" "),
      fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    const [x, y] = s.points.at(-1);
    root.append(svg("circle", { cx: X(x), cy: Y(y), r: 4, fill: s.color, stroke: "var(--surface)",
      "stroke-width": 2 }));
    labels.push({ y: Y(y), text: s.name });
  }
  if (series.length > 1) {  // end labels, pushed apart so that they never overlap
    labels.sort((a, b) => a.y - b.y);
    labels.forEach((l, i) => { if (i) l.y = Math.max(l.y, labels[i - 1].y + 15); });
    let limit = height - bottom;
    for (const l of [...labels].reverse()) { l.y = Math.min(l.y, limit); limit = l.y - 15; }
    for (const l of labels) root.append(svg("text", { class: "name", x: width - right + 10, y: l.y + 4 }, l.text));
  }
  const cross = svg("line", { y1: top, y2: height - bottom, stroke: "var(--muted)", visibility: "hidden" });
  root.append(cross);
  const xs = [...new Set(all.map((p) => p[0]))];
  root.addEventListener("mousemove", (event) => {
    const box = root.getBoundingClientRect();
    const at = (((event.clientX - box.left) / box.width) * width - left) / (width - left - right) * maxX;
    const x = xs.reduce((best, v) => Math.abs(v - at) < Math.abs(best - at) ? v : best);
    cross.setAttribute("x1", X(x));
    cross.setAttribute("x2", X(x));
    cross.setAttribute("visibility", "visible");
    showTip(event, h("strong", {}, `${number(x)} hands`), ...series.map((s) => {
      const p = s.points.find((q) => q[0] === x);
      return p ? h("div", {}, h("span.legend", { style: { margin: 0 } }, h("span", {},
        h("i", { style: { background: s.color } }), `${s.name}: ${format(p[1])}${p[2] ?? ""}`))) : "";
    }));
  });
  root.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  return root;
}

function startForm() {
  const numeric = (value, min, max) => h("input", { type: "number", value, min, max, required: true,
    style: { width: "90px" } });
  const name = h("input", { type: "text", required: true, placeholder: "e.g. six-max", maxLength: 60 });
  const minutes = numeric(15, 1, 10000), players = numeric(2, 2, 10), stack = numeric(100, 2, 10000);
  return h("form.row", { onsubmit: guard(async (event) => {
    event.preventDefault();
    const button = event.target.querySelector("button");
    button.disabled = true;
    button.textContent = "Starting…";
    try {
      const reply = await api("train", { name: name.value, minutes: +minutes.value, players: +players.value,
        stack: +stack.value });
      while (!(await api(path("train", reply.name))).ready) await wait(1000);
      app.run = reply.name;
      await refresh(true);
    } finally {
      button.disabled = false;
      button.textContent = "Start training";
    }
  }) }, h("label", {}, "Name ", name), h("label", {}, "Minutes ", minutes), h("label", {}, "Players ", players),
  h("label", {}, "Stack in BB ", stack), h("button.primary", { type: "submit" }, "Start training"));
}

function exploitForm() {
  const milestones = app.data?.milestones ?? [];
  if (!milestones.length) return h("p.muted", {}, "Train an agent first before measuring its exploitability.");
  const milestone = h("select", { "aria-label": "Target milestone" },
    [...milestones].reverse().map((m) => h("option", { value: m.id }, m.title)));
  const minutes = h("input", { type: "number", value: 5, min: 0.5, max: 10000, step: "any", required: true,
    style: { width: "90px" } });
  const name = h("input", { type: "text", maxLength: 60, placeholder: "Optional name" });
  return h("form.row", { onsubmit: guard(async (event) => {
    event.preventDefault();
    const button = event.target.querySelector("button");
    button.disabled = true;
    button.textContent = "Starting…";
    try {
      const reply = await api("exploits", { run: app.run, milestone: milestone.value, minutes: +minutes.value,
        name: name.value.trim() || undefined });
      app.exploit = reply.name;
      toast(`Exploiter "${reply.name}" started.`);
      await updateExploits($("#exploits"));
    } finally {
      button.disabled = false;
      button.textContent = "Train exploiter";
    }
  }) }, h("label", {}, `Target (${app.run}) `, milestone), h("label", {}, "Minutes ", minutes),
  h("label", {}, "Name ", name), h("button.primary", { type: "submit" }, "Train exploiter"));
}

async function updateExploits(target, force = true) {
  if (!target) return;
  const list = await api("exploits");
  if (!list.length) { delete target.dataset.sig; target.replaceChildren(); return; }
  if (!list.some((e) => e.name === app.exploit)) app.exploit = list[0].name;
  const fmt = (x) => x ? `${signed(x[0], 1)} ± ${number(x[1])}` : "–";
  const detail = app.exploit ? await api(path("exploits", app.exploit)) : null;
  const sig = JSON.stringify([
    list.map((e) => [e.name, e.running, e.stopping, e.summary?.hands, e.summary?.status]),
    detail?.name, detail?.running, detail?.failed, detail?.report?.hands, detail?.metrics?.length,
  ]);
  if (!force && target.dataset.sig === sig) return;
  const nodes = [
    h(".panel", {}, h("h2", {}, "Exploit runs"), h(".scroll", {}, h("table.data", {},
      h("thead", {}, h("tr", {}, h("th", {}, "Name"), h("th", {}, "Target"), h("th", {}, "Status"),
        h("th.n", {}, "Hands"), h("th.n", {}, "Sampled bb/100"), h("th.n", {}, "Greedy bb/100"), h("th", {}, ""))),
      h("tbody", {}, list.map((e) => {
        const tgt = e.config?.target?.run ? `${e.config.target.run} (${e.config.target.title || e.config.target.milestone})`
          : (e.config?.target?.title || "–");
        const st = e.running ? (e.stopping ? "Stopping…" : "Running") : (e.summary?.status || "Idle");
        return h("tr", {},
          h("td", {}, e.name), h("td", {}, tgt), h("td", {}, st),
          h("td.n", {}, e.summary?.hands ? compact(e.summary.hands) : "0"),
          h("td.n", {}, fmt(e.summary?.sampled)), h("td.n", {}, fmt(e.summary?.greedy)),
          h("td", {}, h(".row", {},
            h("button", { "aria-pressed": String(e.name === app.exploit),
              onclick: guard(async () => { app.exploit = e.name; await updateExploits(target); }) }, "View"),
            e.running
              ? h("button", { disabled: e.stopping, onclick: guard(async () => {
                  await api("exploits/stop", { name: e.name });
                  toast("Stopping exploiter after final evaluation.");
                  await updateExploits(target);
                }) }, e.stopping ? "Stopping…" : "Stop")
              : h("button", { onclick: guard(async () => {
                  await api("exploits", { name: e.name, minutes: 5, resume: true });
                  toast("Exploiter continues for 5 minutes.");
                  await updateExploits(target);
                }) }, "+5 min"))));
      }))))),
  ];

  if (detail) {
    const r = detail.report;
    const tile = (k, v) => h("div", {}, h(".muted", {}, k), h(".big", {}, v));
    const sampledPts = detail.metrics.filter((m) => m.sampled).map((m) => [m.hands, m.sampled[0], ` ± ${number(m.sampled[1])}`]);
    const greedyPts = detail.metrics.filter((m) => m.greedy).map((m) => [m.hands, m.greedy[0], ` ± ${number(m.greedy[1])}`]);
    const series = [
      { name: "Sampled", color: "var(--s1)", points: sampledPts },
      { name: "Greedy", color: "var(--s2)", points: greedyPts },
    ];
    nodes.push(h(".panel", {},
      h("h2", {}, `Exploiter: ${detail.name}`),
      detail.failed && h("p", { role: "alert" }, `⚠ Exploiter failed: ${detail.failed}`),
      h(".tiles", { style: { marginBottom: "14px" } },
        tile("Status", detail.running ? "Running" : (r?.status || "Idle")),
        tile("Hands", r?.hands ? compact(r.hands) : "0"),
        tile("Sampled bb/100", fmt(r?.sampled)),
        tile("Greedy bb/100", fmt(r?.greedy))),
      h(".legend", {}, series.map((s) => h("span", {}, h("i", { style: { background: s.color } }), s.name))),
      lineChart(series, { zero: true, format: (v) => signed(v, 1), label: "Exploiter winnings in bb/100" })));

    if (r?.by_position?.length) {
      const labels = r.position_labels || r.by_position.map((_, i) => `Seat ${i + 1}`);
      nodes.push(h(".panel", {}, h("h2", {}, "Exploitability by position"), h(".scroll", {},
        h("table.data", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Position"), h("th.n", {}, "Sampled bb/100"), h("th.n", {}, "Greedy bb/100"))),
          h("tbody", {}, labels.map((lbl, i) => h("tr", {},
            h("td", {}, lbl),
            h("td.n", {}, fmt(r.by_position[i])),
            h("td.n", {}, fmt(r.greedy_by_position?.[i])))))))));
    }
    if (r?.games?.length) {
      const hand = Math.min(app.exploitHand || 0, r.games.length - 1);
      const n = r.games[hand].steps[0].stacks.length;
      const names = seatNames(n, "Exploiter", "Frozen target");
      const wrap = h("div", {}, replayer(r.games[hand].steps, names));
      nodes.push(h(".panel", {},
        h(".row", { style: { marginBottom: "8px" } },
          h("h2", { style: { margin: 0, flex: 1 } }, "Recorded hands against target"),
          h("label", {}, "Hand ", h("select", { onchange: (e) => {
            app.exploitHand = +e.target.value;
            wrap.replaceChildren(replayer(r.games[app.exploitHand].steps, names));
          } }, r.games.map((_, i) => h("option", { value: i, selected: i === hand }, String(i + 1)))))),
        wrap));
    }
    if (r?.opening) {
      nodes.push(h(".panel", {}, h("h2", {}, "Exploiter opening strategy"), openingChart(r.opening)));
    }
  }
  target.dataset.sig = sig;
  target.replaceChildren(...nodes);
}

function viewTraining() {
  const status = h(".stack", { id: "status" });
  const exploits = h(".stack", { id: "exploits" });
  updateTraining(status);
  updateExploits(exploits).catch((err) => toast(err.message));
  return h(".stack", {},
    status,
    h(".panel", {}, h("h2", {}, "Train a new agent"), startForm()),
    h(".panel", {}, h("h2", {}, "Measure exploitability"),
      h("p.muted", {}, "Freeze a milestone and train an exploiter solely to beat it. Positive bb/100 shows how much the frozen agent leaks."),
      exploitForm()),
    exploits);
}

function updateTraining(target) {
  const run = app.data;
  if (!run) { target.replaceChildren(); return; }
  const last = run.metrics.at(-1) ?? { hands: 0, seconds: 0 };
  const speed = run.metrics.findLast((m) => m.hands_per_second)?.hands_per_second;
  const series = BOTS.map(([key, name], i) => ({ name, color: `var(--s${i + 1})`,
    points: run.metrics.filter((m) => m.results?.[key])
      .map((m) => [m.hands, m.results[key][0], ` ± ${number(m.results[key][1])}`]) }));
  const variety = run.metrics.filter((m) => m.entropy !== undefined).map((m) => [m.hands, m.entropy]);
  const tile = (name, value) => h("div", {}, h(".muted", {}, name), h(".big", {}, value));
  const stop = guard(async () => {
    await api("train/stop", { name: run.name });
    toast("Stopping after a final evaluation.");
    await refresh(true);
  });
  const resume = guard(async () => {
    await api("train", { name: run.name, minutes: 15, resume: true });
    toast("Training continues for 15 minutes.");
    await refresh(true);
  });
  target.replaceChildren(
    h(".panel", {},
      h(".row", { style: { marginBottom: "16px" } }, h("h2", { style: { margin: 0, flex: 1 } }, run.name),
        run.running
          ? h("button", { onclick: stop, disabled: run.stopping }, run.stopping ? "Stopping…" : "Stop training")
          : h("button", { onclick: resume }, "Train 15 more minutes")),
      run.failed && h("p", { role: "alert" }, `⚠ Training failed: ${run.failed}`),
      h(".tiles", {}, tile("Status", run.running ? "Training" : "Idle"), tile("Hands played", compact(last.hands)),
        tile("Training time", duration(last.seconds)), tile("Hands per second", speed ? compact(speed) : "–"))),
    h(".panel", {}, h("h2", {}, "Winnings against fixed opponents"),
      h("p.muted", {}, "Big blinds won per 100 hands, by hands trained. Above the dashed zero line, the agent wins."),
      h(".legend", {}, series.map((s) => h("span", {}, h("i", { style: { background: s.color } }), s.name))),
      lineChart(series, { zero: true, format: (v) => signed(v), label: "Winnings per 100 hands against each bot" })),
    h(".panel", {}, h("h2", {}, "How varied its play is"),
      h("p.muted", {}, "Entropy of its choices, by hands trained. It falls as the agent commits to a style."),
      lineChart([{ name: "Entropy", color: "var(--s1)", points: variety }],
        { format: (v) => v.toFixed(2), label: "Policy entropy during training" })),
    h(".panel", {}, h("h2", {}, "Milestones"), h(".scroll", {}, h("table.data", {},
      h("thead", {}, h("tr", {}, h("th", {}, "Milestone"), h("th.n", {}, "Time"),
        BOTS.map(([, name]) => h("th.n", {}, name)), h("th", {}, ""))),
      h("tbody", {}, run.milestones.map((m) => h("tr", {}, h("td", {}, m.title), h("td.n", {}, duration(m.seconds)),
        BOTS.map(([key]) => h("td.n", {},
          m.results[key] ? `${signed(m.results[key][0])} ± ${number(m.results[key][1])}` : "")),
        h("td", {}, h("button", { onclick: () => { app.milestone = m.id; show("replays"); } }, "Watch")))))))));
}

// ---- navigation ----

const VIEWS = { play: viewPlay, advice: viewAdvice, screen: viewScreen, people: viewPeople, replays: viewReplays, training: viewTraining };

function show(tab) {
  app.tab = tab;
  history.replaceState(null, "", "#" + tab);
  hideTip();
  document.querySelectorAll("nav button").forEach((b) =>
    b.dataset.tab === tab ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  $("#main").replaceChildren(VIEWS[tab]());
}

async function refresh(redraw) {
  await loadRuns();
  await loadRun();
  if (redraw) show(app.tab);
  else {
    if ($("#status")) updateTraining($("#status"));
    if ($("#exploits")) updateExploits($("#exploits"), false).catch(() => {});
  }
}

document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", guard(async () => {
  await loadRun();
  show(b.dataset.tab);
})));
$("#run").addEventListener("change", guard(async (event) => {
  app.run = event.target.value;
  app.milestone = null;
  await loadRun();
  show(app.tab);
}));
setInterval(() => {
  // Leave the charts alone while someone is reading a tooltip.
  if (app.tab === "training" && !document.hidden && $("#tip").hidden) refresh(false).catch(() => {});
}, 5000);
guard(async () => {
  const tab = location.hash.slice(1);
  if (tab in VIEWS) app.tab = tab;
  await refresh(true);
})();
