// a2t web UI — Alpine.js component. No build step; styles come from the compiled Tailwind app.css.

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, { method = 'GET', body, form } = {}) {
  const opts = { method, headers: { 'X-A2T-Client': 'web' } };
  if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  if (form) opts.body = form;
  const res = await fetch('/api' + path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    let issues;
    try {
      const j = await res.json();
      issues = j.detail?.issues;
      msg = typeof j.detail === 'string' ? j.detail : (j.detail?.message ?? j.detail?.[0]?.msg ?? JSON.stringify(j.detail));
    } catch { /* not JSON */ }
    throw Object.assign(new Error(msg), { issues });
  }
  return res.json();
}

// Full class strings so Tailwind's scanner finds them.
const PALETTE = [
  { dot: 'bg-indigo-500', text: 'text-indigo-600 dark:text-indigo-400', chip: 'bg-indigo-50 text-indigo-700 ring-indigo-200 dark:bg-indigo-500/10 dark:text-indigo-300 dark:ring-indigo-500/30', avatar: 'bg-indigo-100 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300' },
  { dot: 'bg-emerald-500', text: 'text-emerald-600 dark:text-emerald-400', chip: 'bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/30', avatar: 'bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300' },
  { dot: 'bg-amber-500', text: 'text-amber-600 dark:text-amber-400', chip: 'bg-amber-50 text-amber-700 ring-amber-200 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-500/30', avatar: 'bg-amber-100 text-amber-700 dark:bg-amber-500/20 dark:text-amber-300' },
  { dot: 'bg-sky-500', text: 'text-sky-600 dark:text-sky-400', chip: 'bg-sky-50 text-sky-700 ring-sky-200 dark:bg-sky-500/10 dark:text-sky-300 dark:ring-sky-500/30', avatar: 'bg-sky-100 text-sky-700 dark:bg-sky-500/20 dark:text-sky-300' },
  { dot: 'bg-rose-500', text: 'text-rose-600 dark:text-rose-400', chip: 'bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/30', avatar: 'bg-rose-100 text-rose-700 dark:bg-rose-500/20 dark:text-rose-300' },
  { dot: 'bg-violet-500', text: 'text-violet-600 dark:text-violet-400', chip: 'bg-violet-50 text-violet-700 ring-violet-200 dark:bg-violet-500/10 dark:text-violet-300 dark:ring-violet-500/30', avatar: 'bg-violet-100 text-violet-700 dark:bg-violet-500/20 dark:text-violet-300' },
  { dot: 'bg-teal-500', text: 'text-teal-600 dark:text-teal-400', chip: 'bg-teal-50 text-teal-700 ring-teal-200 dark:bg-teal-500/10 dark:text-teal-300 dark:ring-teal-500/30', avatar: 'bg-teal-100 text-teal-700 dark:bg-teal-500/20 dark:text-teal-300' },
  { dot: 'bg-orange-500', text: 'text-orange-600 dark:text-orange-400', chip: 'bg-orange-50 text-orange-700 ring-orange-200 dark:bg-orange-500/10 dark:text-orange-300 dark:ring-orange-500/30', avatar: 'bg-orange-100 text-orange-700 dark:bg-orange-500/20 dark:text-orange-300' },
];
const NEUTRAL = { dot: 'bg-slate-400', text: 'text-slate-500 dark:text-slate-400', chip: 'bg-slate-100 text-slate-600 ring-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:ring-slate-700', avatar: 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300' };

const LANGUAGES = [
  ['', 'Auto-detect'], ['en', 'English'], ['es', 'Spanish'], ['fr', 'French'], ['de', 'German'], ['pt', 'Portuguese'],
  ['it', 'Italian'], ['nl', 'Dutch'], ['zh', 'Chinese'], ['ja', 'Japanese'], ['ko', 'Korean'], ['ru', 'Russian'],
  ['ar', 'Arabic'], ['hi', 'Hindi'],
];

const DEFAULT_PROC = {
  transcribe: true, refine: true, language: '', speakers: '', context: '', glossary: '',
  model: '', ollama_model: '', think: false, device: 'cpu', me: 'Me',
  useEleven: false, // per-run choice, seeded from the server-side master switch (never stored in the browser)
};

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function loadPref(key, fallback) {
  try { return { ...fallback, ...JSON.parse(localStorage.getItem(key) || '{}') }; } catch { return { ...fallback }; }
}
function savePref(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode etc. */ }
}

function app() {
  return {
    // ---- state ------------------------------------------------------------------------------
    languages: LANGUAGES,
    health: null,
    status: { recording: { active: false }, job: null },
    offline: false,
    stale: false, // this tab runs an older version of the UI than the server serves
    restartNeeded: false, // the server is still running older code than what is now on disk
    pageBuild: document.querySelector('meta[name=a2t-build]')?.content ?? '',
    sessions: [],
    view: 'record', // 'record' | 'session'
    sid: null,
    session: null,
    transcript: null, // { kind, meta, segments }
    turns: [],
    flat: [],
    tview: 'cleaned', // 'cleaned' | 'original'
    q: '',
    matchPos: 0,
    matchList: [],
    qRe: null,
    speakerFilter: null,
    follow: true,
    activeSeg: -1,
    toasts: [],
    dragging: false,
    rec: { ...loadPref('a2t.rec', { system: true, mic: false, device: '', name: '', auto: true }), starting: false, stopping: false, error: '' },
    proc: loadPref('a2t.proc', DEFAULT_PROC),
    showProcess: false,
    processing: false,
    processError: '',
    dismissedJob: null,
    confirmDelete: false,
    renaming: null,
    renameValue: '',
    lastJobState: null,
    confirmEleven: false,
    elevenSwitching: false,
    startedJobs: new Set(), // ids of jobs started from this tab: their completion must never be missed
    theme: 'system', // 'system' | 'light' | 'dark'

    // personal dictionary
    dict: { path: '', text: '', entries: 0, terms: 0, issues: [] },
    dictOpen: false,
    dictDraft: '',
    dictSaving: false,
    dictIssues: [],
    dictTry: '',
    dictTryOut: { text: '', hits: [] },
    dictTimer: null,
    sel: null, // { text, x, y } while words are selected in the transcript
    addDlg: { open: false, heard: '', correct: '', here: true, all: false, busy: false, error: '' },

    // known voices
    voices: { people: [], auto_label: true, thresholds: { auto: 0.7, suggest: 0.5, margin: 0.12, min_consistency: 0.75 } },
    voicesOpen: false,
    voiceBusy: '', // what is being worked on right now (a speaker name, or 'recognize')
    voiceEditId: null,
    voiceEditValue: '',
    voiceMerge: [],
    rememberPrompt: null, // { label } offered right after you name a speaker
    ownVoiceDismissed: (() => { try { return localStorage.getItem('a2t.ownVoiceDismissed') === '1'; } catch { return false; } })(),

    // ---- lifecycle --------------------------------------------------------------------------
    async init() {
      try { this.theme = localStorage.getItem('a2t.theme') || 'system'; } catch { /* ignore */ }
      matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.applyTheme());
      window.addEventListener('hashchange', () => this.route());
      await Promise.all([this.loadHealth(), this.loadSessions(), this.loadDictionary(), this.loadVoices()]);
      this.route();
      for (const key of ['dictDraft', 'dictTry']) this.$watch(key, () => this.scheduleDictTest());
      document.addEventListener('selectionchange', () => { if (!getSelection()?.toString().trim()) this.sel = null; });
      window.addEventListener('scroll', () => { this.sel = null; }, true);
      this.poll();
      this.$watch('rec', () => savePref('a2t.rec', { system: this.rec.system, mic: this.rec.mic, device: this.rec.device, name: '', auto: this.rec.auto }), { deep: true });
      this.$watch('proc', () => savePref('a2t.proc', { ...this.proc, useEleven: false }), { deep: true });
      for (const key of ['q', 'tview', 'speakerFilter']) this.$watch(key, () => this.recomputeMatches());
    },

    async poll() {
      for (;;) {
        try {
          this.status = await api('/status');
          this.offline = false;
          this.onStatus();
        } catch {
          this.offline = true;
        }
        await sleep(this.status.recording?.active ? 250 : 1000);
      }
    },

    onStatus() {
      // The switch may have been flipped in another tab: refresh our view of it (at most every 3 s, whatever happens).
      if (this.status.elevenlabs_active !== undefined && this.status.elevenlabs_active !== this.eleven.active
          && !this.elevenSwitching && Date.now() - (this._eleSync || 0) > 3000) {
        this._eleSync = Date.now();
        this.loadHealth();
      }
      this.restartNeeded = !!this.status.restart_needed;
      const serverBuild = this.status.build;
      if (serverBuild && this.pageBuild && !this.pageBuild.startsWith('__') && serverBuild !== this.pageBuild) this.stale = true;
      const job = this.status.job;
      const state = job?.state ?? null;
      const key = job ? `${job.id}:${state}` : null;
      if (key !== this.lastJobState) {
        const was = this.lastJobState;
        this.lastJobState = key;
        const finished = job && ['done', 'error', 'cancelled'].includes(state);
        // A fast job (a short clip, a quick API) can finish between two polls, so the page never sees it
        // "running"; jobs started from this tab are therefore tracked by id.
        if (finished && ((was && was.startsWith(job.id + ':')) || this.startedJobs.has(job.id))) {
          this.startedJobs.delete(job.id);
          this.loadSessions();
          if (job.session_id === this.sid) { this.loadSession(); }
          if (state === 'done') this.toast('Processing finished' + (job.usage ? ` · ${this.usageSentence(job.usage)}` : ''), 'success', job.usage ? 9000 : 4500);
        } else if (finished && !was) {
          this.dismissedJob = job.id; // finished before this tab opened: don't resurface it
        }
      }
    },

    cycleTheme() {
      this.theme = { system: 'light', light: 'dark', dark: 'system' }[this.theme];
      try { this.theme === 'system' ? localStorage.removeItem('a2t.theme') : localStorage.setItem('a2t.theme', this.theme); } catch { /* ignore */ }
      this.applyTheme();
    },
    applyTheme() {
      const dark = this.theme === 'dark' || (this.theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
      document.documentElement.classList.toggle('dark', dark);
    },

    route() {
      const m = location.hash.match(/^#\/s\/([\w.-]+)(\/process)?$/);
      if (m) {
        this.openSession(m[1]).then(() => { if (m[2]) this.openProcess(); });
      } else {
        this.view = 'record';
        this.sid = null;
        // Leaving a recording must also drop it: otherwise its (hidden) audio player keeps a stale source
        // (it asked the server for /api/sessions/null/audio) and could keep playing.
        this.session = null; this.transcript = null; this.turns = []; this.flat = []; this.activeSeg = -1;
        this.loadHealth();
      }
    },

    // ---- data loading -----------------------------------------------------------------------
    async loadHealth(refreshDevices = false) {
      try {
        this.health = await api('/health' + (refreshDevices ? '?refresh_devices=true' : ''));
        const d = this.health.defaults;
        if (!this.proc.model) this.proc.model = d.whisper_model;
        if (!this.proc.ollama_model) this.proc.ollama_model = d.ollama_model;
        if (this.rec.device === '' && this.health.mic_devices.length) {
          this.rec.device = String(this.health.mic_devices.find((x) => x.default)?.index ?? this.health.mic_devices[0].index);
        }
      } catch (e) { /* the poll loop shows connectivity problems */ }
    },

    async loadSessions() {
      try { this.sessions = await api('/sessions'); } catch (e) { this.toast(e.message, 'error'); }
    },

    async openSession(id) {
      this.view = 'session';
      this.sid = id;
      this.q = ''; this.speakerFilter = null; this.activeSeg = -1; this.renaming = null;
      await this.loadSession();
    },

    async loadSession() {
      const id = this.sid;
      try {
        this.session = await api(`/sessions/${id}`);
      } catch (e) {
        if (id === this.sid) { this.toast('Recording not found', 'error'); location.hash = '#/'; }
        return;
      }
      this.transcript = null; this.turns = []; this.flat = [];
      if (this.session.status === 'transcribed' || this.session.status === 'cleaned') {
        try {
          const t = await api(`/sessions/${id}/transcript`);
          if (id !== this.sid) return;
          this.transcript = t;
          if (t.kind !== 'cleaned') this.tview = 'cleaned';
          this.buildTurns();
        } catch (e) { this.toast(e.message, 'error'); }
      }
    },

    buildTurns() {
      const turns = [];
      this.flat = (this.transcript?.segments ?? []).map((s, i) => ({ i, start: s.start, end: s.end, text: s.text, raw: s.raw_text, status: s.status, speaker: s.speaker }));
      for (const seg of this.flat) {
        const last = turns[turns.length - 1];
        if (last && last.speaker === seg.speaker && seg.start - last.end <= 10) {
          last.segs.push(seg); last.end = seg.end;
        } else {
          turns.push({ speaker: seg.speaker, start: seg.start, end: seg.end, segs: [seg] });
        }
      }
      this.turns = turns;
      this.recomputeMatches();
    },

    // ---- recording --------------------------------------------------------------------------
    get recording() { return this.status.recording; },
    get canStart() { return (this.rec.system || this.rec.mic) && !this.rec.starting && !this.recording.active; },

    async startRecording() {
      this.rec.error = ''; this.rec.starting = true;
      try {
        await api('/recording/start', { method: 'POST', body: {
          system: this.rec.system, mic: this.rec.mic,
          mic_device: this.rec.mic ? (this.rec.device || null) : null,
          name: this.rec.name.trim() || null,
        } });
        this.status = await api('/status');
      } catch (e) {
        this.rec.error = e.message;
      } finally {
        this.rec.starting = false;
      }
    },

    async stopRecording() {
      this.rec.stopping = true;
      try {
        const r = await api('/recording/stop', { method: 'POST' });
        r.warnings.forEach((w) => this.toast(w, 'warn', 9000));
        this.rec.name = '';
        await this.loadSessions();
        location.hash = `#/s/${r.session_id}`;
        if (this.rec.auto) await this.autoProcess(r.session_id);
      } catch (e) {
        this.toast(e.message, 'error');
      } finally {
        this.rec.stopping = false;
      }
    },

    async autoProcess(id) {
      const body = this.procBody();
      // Automatic processing follows the master switch: ElevenLabs only when it has been turned on (off by default).
      body.engine = this.eleven.active ? 'elevenlabs' : 'whisper';
      if (body.refine && !this.health?.ollama?.ok) {
        body.refine = false;
        this.toast('Ollama is not running, so the clean-up step was skipped. You can run it later.', 'warn', 9000);
      }
      try {
        const job = await api(`/sessions/${id}/process`, { method: 'POST', body });
        this.startedJobs.add(job.id);
      } catch (e) { this.toast(e.message, 'error'); }
    },

    meterPct(level) {
      const db = 20 * Math.log10(Math.max(level, 1e-5));
      return Math.round(Math.min(Math.max((db + 60) / 60, 0), 1) * 100);
    },
    meterColor(level) { return level > 0.8 ? 'bg-rose-500' : level > 0.5 ? 'bg-amber-400' : 'bg-emerald-500'; },
    sourceLabel(name) { return name === 'system' ? 'System audio' : 'Microphone'; },
    sourceWarning(src) {
      if (!src.alive) return `The ${this.sourceLabel(src.name).toLowerCase()} recorder stopped unexpectedly.`;
      if (this.recording.elapsed > 8 && src.peak < 0.002) {
        return src.name === 'system'
          ? 'No system audio detected yet. Is anything playing? If this is your first time, check the Screen & System Audio Recording permission.'
          : 'No sound from the microphone yet. Check the selected input and the Microphone permission.';
      }
      return '';
    },

    // ---- processing -------------------------------------------------------------------------
    get hasRaw() { return !!this.session && ['transcribed', 'cleaned'].includes(this.session.status); },
    get myJob() {
      const j = this.status.job;
      return j && j.session_id === this.sid && j.id !== this.dismissedJob ? j : null;
    },
    get jobRunning() { return ['queued', 'running'].includes(this.status.job?.state); },

    openProcess() {
      this.processError = '';
      this.loadHealth();
      this.proc.transcribe = true; // a per-run choice: remembering "clean-up only" used to hide options next time
      this.proc.useEleven = this.eleven.active; // the master switch sets the default; this run may still opt out
      this.showProcess = true;
    },

    procBody() {
      const p = this.proc;
      return {
        transcribe: p.transcribe, refine: p.refine, model: p.model, language: p.language || null,
        speakers: p.speakers === '' || p.speakers === null ? null : Number(p.speakers),
        diarize: true, glossary: p.glossary.split('\n').map((s) => s.trim()).filter(Boolean),
        context: p.context.trim(), me: p.me.trim() || 'Me', ollama_model: p.ollama_model, think: p.think, device: p.device,
        engine: p.useEleven && p.transcribe && this.eleven.active ? 'elevenlabs' : 'whisper',
      };
    },

    get eleven() { return this.health?.elevenlabs ?? { configured: false, enabled: false, active: false, voices: [], warnings: [], env_hint: '', models: [], price_per_hour: null }; },
    // "New recording" starts from the safe default: ElevenLabs goes back OFF (turn it on again in the top bar if this
    // one should use it). Not while a recording is already running: that button is then just the way back to it,
    // and silently changing where its audio goes would be wrong.
    async newRecording() {
      if (this.recording.active || !this.eleven.active) return;
      await this.setEleven(false, 'New recording: ElevenLabs was turned off, so this one stays on this Mac. Turn it on in the top bar if you want it.');
    },

    // The master switch. Turning it ON asks first (it uploads audio); turning it OFF is immediate.
    toggleEleven() {
      if (!this.eleven.configured) {
        this.toast(`ElevenLabs isn't set up. Add ELEVENLABS_API_KEY to ${this.eleven.env_hint}, then reload the page.`, 'info', 9000);
      } else if (this.eleven.active) {
        this.setEleven(false);
      } else {
        this.confirmEleven = true;
      }
    },
    async setEleven(on, message) {
      this.elevenSwitching = true;
      try {
        await api('/settings', { method: 'PUT', body: { elevenlabs_enabled: on } });
        await this.loadHealth();
        this.confirmEleven = false;
        if (this.showProcess) this.proc.useEleven = on;
        this.toast(message ?? (on ? 'ElevenLabs is ON: recordings will be uploaded to ElevenLabs until you turn it off.' : 'ElevenLabs is OFF: everything stays on this Mac.'), on ? 'warn' : 'success', 6000);
      } catch (e) {
        this.confirmEleven = false;
        this.toast(e.message, 'error', 8000);
      } finally {
        this.elevenSwitching = false;
      }
    },
    get elevenBlocked() { return this.proc.useEleven && this.proc.transcribe && !this.eleven.active; },
    // ---- ElevenLabs cost: credits are exactly what ElevenLabs reported; dollars = audio hours × the rate in .env ----
    fmtMoney(v, cur) {
      if (v == null) return '';
      const sym = !cur || cur === 'usd' ? '$' : `${cur.toUpperCase()} `;
      if (v >= 0.01) return sym + v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      return v >= 0.0001 ? sym + v.toFixed(4) : `<${sym}0.0001`;
    },
    creditsText(u) {
      if (!u) return '';
      if (u.credits == null && u.cost == null) return 'cost not reported';
      const parts = [];
      if (u.credits != null) parts.push(`${u.credits.toLocaleString()} credit${u.credits === 1 ? '' : 's'}`);
      if (u.cost != null) parts.push(`≈ ${this.fmtMoney(u.cost, u.currency)}`);
      return parts.join(' · ');
    },
    usageSentence(u) {
      return !u ? '' : u.credits == null && u.cost == null ? 'ElevenLabs did not report what this cost.' : `ElevenLabs charged ${this.creditsText(u)}`;
    },
    creditsTitle(u) {
      if (!u) return '';
      const lines = ['What ElevenLabs charged to transcribe this recording.'];
      if (u.credits != null) lines.push(`Credits: ${u.credits.toLocaleString()}, exactly as reported by ElevenLabs.`);
      if (u.cost_source === 'calculated') lines.push(`Dollars: ${(u.seconds / 3600).toFixed(4)} h of audio × ${this.fmtMoney(u.rate_per_hour)}/hour (the rate set in .env). Optional surcharges such as key terms (+20%) are not included here, but are in the credits.`);
      else if (u.cost_source === 'reported') lines.push('Dollars: as reported by ElevenLabs, before overages.');
      else lines.push('No dollar rate is set for this model (ELEVENLABS_PRICE_PER_HOUR in .env).');
      const tracks = Object.entries(u.per_track ?? {});
      if (tracks.length > 1) lines.push(tracks.map(([t, x]) => `${t}: ${x.credits ?? '?'} credits`).join(', '));
      return lines.join('\n');
    },
    elevenSpeakerRows(s) {
      return Object.entries(s?.elevenlabs_speakers ?? {}).flatMap(([track, ids]) =>
        Object.entries(ids).map(([id, label]) => ({ track, id, label })));
    },

    get refineBlocked() { return this.proc.refine && !this.health?.ollama?.ok; },
    get modelInfo() { return this.health?.whisper_models?.find((m) => m.name === this.proc.model); },

    async startProcess() {
      this.processError = ''; this.processing = true;
      try {
        const job = await api(`/sessions/${this.sid}/process`, { method: 'POST', body: this.procBody() });
        this.startedJobs.add(job.id);
        this.dismissedJob = null;
        this.showProcess = false;
        this.status = await api('/status');
      } catch (e) {
        this.processError = e.message;
      } finally {
        this.processing = false;
      }
    },

    async cancelJob() {
      try { await api('/jobs/cancel', { method: 'POST' }); } catch (e) { this.toast(e.message, 'error'); }
    },

    fraction(job) {
      const acts = job.activities;
      return acts.length ? acts[acts.length - 1].fraction : 0;
    },

    // ---- transcript -------------------------------------------------------------------------
    speakerStyle(name) {
      if (!name) return NEUTRAL;
      const names = this.transcript?.meta?.speakers ?? [];
      const i = names.indexOf(name);
      return i < 0 ? NEUTRAL : PALETTE[i % PALETTE.length];
    },
    initials(name) {
      if (!name) return '?';
      const m = name.match(/^(\w)\w*\s+(\d+)$/);
      if (m) return m[1].toUpperCase() + m[2];
      const words = name.split(/\s+/);
      return (words.length > 1 ? words.slice(0, 2).map((w) => w[0]).join('') : name.slice(0, 2)).toUpperCase();
    },
    speakerStats() {
      const totals = {};
      for (const s of this.flat) if (s.speaker) totals[s.speaker] = (totals[s.speaker] || 0) + (s.end - s.start);
      const sum = Object.values(totals).reduce((a, b) => a + b, 0) || 1;
      return Object.entries(totals).sort((a, b) => b[1] - a[1]).map(([name, secs]) => ({ name, pct: Math.round((secs / sum) * 100) }));
    },
    toggleSpeaker(name) { this.speakerFilter = this.speakerFilter === name ? null : name; },
    visibleTurns() { return this.speakerFilter ? this.turns.filter((t) => t.speaker === this.speakerFilter) : this.turns; },
    segText(seg) { return this.tview === 'original' && seg.raw ? seg.raw : seg.text; },
    segTitle(seg) {
      if (seg.status === 'fallback') return "Kept as Whisper's original text (the AI's edit was rejected as unfaithful)";
      if (seg.raw && seg.raw !== seg.text) return `Original: ${seg.raw}`;
      return '';
    },
    hl(seg) {
      const text = esc(this.segText(seg));
      return this.qRe ? text.replace(this.qRe, (m) => `<mark>${m}</mark>`) : text;
    },
    // Matches are computed once per change (not per rendered segment) to stay fast on hour-long transcripts.
    recomputeMatches() {
      const q = this.q.trim();
      this.matchPos = 0;
      this.qRe = q ? new RegExp(esc(q).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi') : null;
      const lower = q.toLowerCase();
      this.matchList = !q ? [] : this.flat
        .filter((s) => this.segText(s).toLowerCase().includes(lower) && (!this.speakerFilter || s.speaker === this.speakerFilter))
        .map((s) => s.i);
    },
    stepMatch(dir) {
      const m = this.matchList;
      if (!m.length) return;
      this.matchPos = (this.matchPos + dir + m.length) % m.length;
      this.scrollToSeg(m[this.matchPos]);
    },
    scrollToSeg(i) { document.getElementById(`seg-${i}`)?.scrollIntoView({ block: 'center', behavior: 'smooth' }); },

    // audio sync
    get audio() { return this.$refs.player; },
    seek(t) {
      const a = this.audio;
      if (!a) return;
      a.currentTime = Math.max(0, t);
      a.play().catch(() => {});
    },
    onTimeUpdate() {
      const t = this.audio.currentTime;
      const f = this.flat;
      let lo = 0, hi = f.length - 1, idx = -1;
      while (lo <= hi) { const mid = (lo + hi) >> 1; if (f[mid].start <= t + 0.05) { idx = mid; lo = mid + 1; } else hi = mid - 1; }
      if (idx !== this.activeSeg) {
        this.activeSeg = idx;
        if (this.follow && idx >= 0 && !this.audio.paused) this.scrollToSeg(idx);
      }
    },

    startRename(name) { this.renaming = name; this.renameValue = name; }, // the input focuses + selects itself (x-init)
    async commitRename() {
      const from = this.renaming, to = this.renameValue.trim();
      this.renaming = null;
      if (!from || !to || from === to) return;
      const merged = (this.transcript?.meta?.speakers ?? []).includes(to);
      try {
        this.session = await api(`/sessions/${this.sid}/rename-speakers`, { method: 'POST', body: { mapping: { [from]: to } } });
        if (this.speakerFilter === from) this.speakerFilter = to;
        await this.loadSession();
        await this.loadSessions();
        this.toast(merged ? `Merged “${from}” into “${to}”` : `Renamed “${from}” to “${to}”`, 'success');
        this.rememberPrompt = !merged && this.canRemember(to) ? { label: to } : null; // offer to remember their voice
      } catch (e) { this.toast(e.message, 'error'); }
    },

    async copyTranscript() {
      const kind = this.transcript?.kind === 'cleaned' ? 'cleaned' : 'raw';
      try {
        const res = await fetch(`/api/sessions/${this.sid}/export?kind=${kind}&format=md`);
        if (!res.ok) throw new Error('Could not load the transcript');
        await navigator.clipboard.writeText(await res.text());
        this.toast('Transcript copied — paste it into your AI tool of choice', 'success');
      } catch (e) { this.toast(e.message, 'error'); }
    },

    async deleteSession() {
      try {
        await api(`/sessions/${this.sid}`, { method: 'DELETE' });
        this.confirmDelete = false;
        this.toast('Moved to the Trash', 'success');
        await this.loadSessions();
        location.hash = '#/';
      } catch (e) { this.confirmDelete = false; this.toast(e.message, 'error'); }
    },

    // ---- personal dictionary ----------------------------------------------------------------
    async loadDictionary() {
      try { this.dict = await api('/dictionary'); } catch { /* shown when the dialog opens */ }
    },
    async openDictionary() {
      await this.loadDictionary();
      this.dictDraft = this.dict.text;
      this.dictIssues = [];
      this.dictOpen = true;
      this.runDictTest();
    },
    get dictDirty() { return this.dictDraft !== this.dict.text; },
    closeDictionary() {
      if (this.dictDirty && !confirm('Discard your unsaved dictionary changes?')) return;
      this.dictOpen = false;
    },
    scheduleDictTest() {
      clearTimeout(this.dictTimer);
      this.dictTimer = setTimeout(() => this.runDictTest(), 250);
    },
    async runDictTest() {
      if (!this.dictOpen) return;
      try {
        const r = await api('/dictionary/test', { method: 'POST', body: { text: this.dictTry, dictionary: this.dictDraft } });
        this.dictTryOut = r;
        this.dictIssues = r.issues;
      } catch { /* keep the previous result */ }
    },
    get dictHasErrors() { return this.dictIssues.some((i) => i.error); },
    async saveDictionary(applyToAll = false) {
      this.dictSaving = true;
      try {
        this.dict = await api('/dictionary', { method: 'PUT', body: { text: this.dictDraft } });
        this.dictOpen = false;
        this.toast(`Dictionary saved (${this.dict.entries} replacement${this.dict.entries === 1 ? '' : 's'}, ${this.dict.terms} remembered spelling${this.dict.terms === 1 ? '' : 's'})`, 'success');
        if (applyToAll) await this.applyDictionary(null);
      } catch (e) {
        this.dictIssues = e.issues ?? [{ line: 0, message: e.message, error: true }];
      } finally {
        this.dictSaving = false;
      }
    },
    async applyDictionary(sessionId) {
      const r = await api('/dictionary/apply', { method: 'POST', body: { session_id: sessionId } });
      await this.loadSessions();
      if (this.sid) await this.loadSession();
      if (sessionId && r.skipped.includes(sessionId)) {
        this.toast('This recording is being processed right now. The dictionary will apply to the next run.', 'warn', 8000);
      } else if (r.replacements) {
        this.toast(`Fixed ${r.replacements} term${r.replacements === 1 ? '' : 's'} in ${r.sessions_changed} recording${r.sessions_changed === 1 ? '' : 's'}: ${r.hits.slice(0, 3).map((h) => `${h.heard} → ${h.correct}`).join(', ')}`, 'success', 7000);
      } else {
        this.toast('Nothing to change: those terms already read correctly.', 'info');
      }
      return r;
    },
    issueClass(i) { return i.error ? 'text-rose-700 dark:text-rose-300' : 'text-amber-700 dark:text-amber-300'; },

    // select a word in the transcript → "Add to dictionary"
    hasSelection() { return !!getSelection()?.toString().trim(); },
    // A click on a sentence seeks the audio, but slightly delayed so a double-click (select a word) cancels it.
    onSegClick(seg, event) {
      clearTimeout(this.seekTimer);
      if (event.detail > 1 || this.hasSelection()) return;
      this.seekTimer = setTimeout(() => { if (!this.hasSelection()) this.seek(seg.start); }, 230);
    },
    onSelect(container) {
      const s = getSelection();
      const text = (s?.toString() ?? '').replace(/\s+/g, ' ').replace(/^[\s"'(\[]+|[\s.,;:!?"')\]]+$/g, '');
      if (!s || !text || text.length > 60 || !container.contains(s.anchorNode)) { this.sel = null; return; }
      const r = s.getRangeAt(0).getBoundingClientRect();
      this.sel = { text, x: Math.min(Math.max(r.left + r.width / 2, 110), innerWidth - 110), y: r.bottom + 8 };
    },
    openAdd() {
      this.addDlg = { open: true, heard: this.sel.text, correct: '', here: true, all: false, busy: false, error: '' };
      this.sel = null;
      getSelection()?.removeAllRanges();
      this.$nextTick(() => this.$refs.addCorrect?.focus());
    },
    async submitAdd() {
      const d = this.addDlg;
      if (!d.heard.trim() || !d.correct.trim()) { d.error = 'Fill in both fields.'; return; }
      d.busy = true; d.error = '';
      try {
        await api('/dictionary/add', { method: 'POST', body: { heard: [d.heard.trim()], correct: d.correct.trim() } });
        await this.loadDictionary();
        d.open = false;
        if (d.all) await this.applyDictionary(null);
        else if (d.here) await this.applyDictionary(this.sid);
        else this.toast(`Added “${d.heard.trim()}” → “${d.correct.trim()}” to the dictionary`, 'success');
      } catch (e) {
        d.error = e.message;
      } finally {
        d.busy = false;
      }
    },

    // ---- known voices -----------------------------------------------------------------------
    async loadVoices() {
      try { this.voices = await api('/voices'); } catch { /* shown when the dialog opens */ }
    },
    isGeneric(name) { return /^Speaker \d+$/.test(name || ''); },
    get voiceMatches() { return this.session?.speaker_matches ?? {}; },
    canRemember(name) {
      return !!name && !this.isGeneric(name) && !!this.session?.tracks?.length && !this.isRemembered(name);
    },
    // "Remembered" only while that person is really still in the registry (they may have been forgotten since).
    isRemembered(name) {
      const m = this.voiceMatches[name];
      return m?.status === 'confirmed' && this.voices.people.some((p) => p.id === m.person_id);
    },
    hasUnnamed() { return (this.transcript?.meta?.speakers ?? []).some((n) => this.isGeneric(n)); },
    // the "what the app did / suggests" rows under the speaker chips
    voiceRows() {
      return Object.entries(this.voiceMatches)
        .filter(([, m]) => m.status === 'auto' || m.status === 'suggested')
        .map(([key, m]) => ({ key, ...m, pct: Math.round(m.score * 100), mixed: m.consistency != null && m.consistency < this.voices.thresholds.min_consistency }));
    },
    // Offer to remember your own voice once, from the microphone track (it's what labels you "Me").
    ownVoiceTip() {
      return !this.ownVoiceDismissed && this.session?.tracks?.includes('mic') && this.session?.tracks?.includes('system')
        && (this.transcript?.meta?.speakers ?? []).includes('Me') && !this.isRemembered('Me')
        && !this.voices.people.some((p) => p.name.toLowerCase() === 'me');
    },
    dismissOwnVoice() {
      this.ownVoiceDismissed = true;
      try { localStorage.setItem('a2t.ownVoiceDismissed', '1'); } catch { /* ignore */ }
    },
    async voiceAction(busyKey, call, success) {
      this.voiceBusy = busyKey;
      try {
        const r = await call();
        await this.loadSession();
        await Promise.all([this.loadSessions(), this.loadVoices()]);
        if (success) this.toast(success(r), 'success', 6000);
        return r;
      } catch (e) {
        this.toast(e.message, 'error', 9000);
      } finally {
        this.voiceBusy = '';
      }
    },
    async rememberVoice(label, name) {
      this.rememberPrompt = null;
      return this.voiceAction(label, () => api(`/sessions/${this.sid}/voices/remember`, { method: 'POST', body: { label, name: name || null } }),
        (r) => `Remembered ${r.person.name}'s voice (${r.person.recordings} recording${r.person.recordings === 1 ? '' : 's'}). They'll be recognised next time.`);
    },
    acceptVoice(label) {
      return this.voiceAction(label, () => api(`/sessions/${this.sid}/voices/accept`, { method: 'POST', body: { label } }),
        (r) => `${label} is ${r.person.name}. Their voiceprint learned from this recording too.`);
    },
    dismissVoice(label) {
      return this.voiceAction(label, () => api(`/sessions/${this.sid}/voices/dismiss`, { method: 'POST', body: { label } }), () => 'OK, not suggesting them for this speaker again.');
    },
    undoVoice(name) {
      return this.voiceAction(name, () => api(`/sessions/${this.sid}/voices/undo`, { method: 'POST', body: { label: name } }),
        (r) => `${name} is “${r.restored}” again. That match won't be repeated for this speaker.`);
    },
    recognizeVoices() {
      return this.voiceAction('recognize', () => api(`/sessions/${this.sid}/voices/recognize`, { method: 'POST' }), (r) => {
        const all = Object.values(r.matches);
        const auto = all.filter((m) => m.status === 'auto').length, sug = all.length - auto;
        return !all.length ? 'No known voices found among the unnamed speakers.'
          : `${auto ? `Named ${auto} speaker${auto === 1 ? '' : 's'} from the registry` : ''}${auto && sug ? ' and ' : ''}${sug ? `${auto ? 'made ' : 'Made '}${sug} suggestion${sug === 1 ? '' : 's'}` : ''}.`;
      });
    },
    async openVoices() { await this.loadVoices(); this.voiceMerge = []; this.voiceEditId = null; this.voicesOpen = true; },
    startVoiceRename(p) { this.voiceEditId = p.id; this.voiceEditValue = p.name; },
    async commitVoiceRename() {
      const id = this.voiceEditId, name = this.voiceEditValue.trim();
      this.voiceEditId = null;
      const current = this.voices.people.find((p) => p.id === id);
      if (!id || !name || name === current?.name) return;
      try { await api(`/voices/${id}`, { method: 'PATCH', body: { name } }); await this.loadVoices(); } catch (e) { this.toast(e.message, 'error', 8000); }
    },
    async forgetVoice(p) {
      if (!confirm(`Forget ${p.name}'s voice? Transcripts keep the names already written in them.`)) return;
      try { await api(`/voices/${p.id}`, { method: 'DELETE' }); this.voiceMerge = this.voiceMerge.filter((i) => i !== p.id); await this.loadVoices(); if (this.sid) await this.loadSession(); this.toast(`Forgot ${p.name}.`, 'success'); }
      catch (e) { this.toast(e.message, 'error', 8000); }
    },
    async mergeVoices() {
      const people = this.voices.people.filter((p) => this.voiceMerge.includes(p.id));
      if (people.length < 2) return;
      try { await api('/voices/merge', { method: 'POST', body: { ids: people.map((p) => p.id), name: people[0].name } }); this.voiceMerge = []; await this.loadVoices(); this.toast(`Merged into ${people[0].name}.`, 'success'); }
      catch (e) { this.toast(e.message, 'error', 8000); }
    },
    async setAutoLabel(on) {
      try { await api('/settings', { method: 'PUT', body: { speaker_auto_label: on } }); await this.loadVoices(); } catch (e) { this.toast(e.message, 'error'); }
    },
    fmtSeconds(s) { return s < 90 ? `${s} s` : `${Math.round(s / 60)} min`; },

    // ---- import -----------------------------------------------------------------------------
    async importFile(file) {
      if (!file) return;
      const form = new FormData();
      form.append('file', file);
      this.toast(`Importing ${file.name}…`, 'info', 2500);
      try {
        const r = await api('/import', { method: 'POST', form });
        await this.loadSessions();
        location.hash = `#/s/${r.session_id}/process`;
      } catch (e) { this.toast(e.message, 'error', 8000); }
    },
    onDragOver(e) { if (e.dataTransfer?.types?.includes('Files')) { e.preventDefault(); this.dragging = true; } },
    onDrop(e) { this.dragging = false; this.importFile(e.dataTransfer?.files?.[0]); },

    // ---- formatting & toasts ----------------------------------------------------------------
    fmtClock(sec) {
      sec = Math.max(0, Math.floor(sec));
      const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
      const mm = String(m).padStart(h ? 2 : 1, '0'), ss = String(s).padStart(2, '0');
      return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
    },
    fmtDuration(sec) {
      if (!sec) return '';
      if (sec < 60) return `${Math.round(sec)} s`;
      const m = Math.round(sec / 60);
      return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
    },
    fmtDate(iso) {
      if (!iso) return '';
      return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
    },
    title(s) { return s.name || this.fmtDate(s.created) || s.id; },
    statusBadge(s) {
      if (this.status.recording.active && this.status.recording.session_id === s.id) return { text: 'Recording', cls: 'bg-rose-100 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300', pulse: true };
      const j = this.status.job;
      if (j && j.session_id === s.id && ['queued', 'running'].includes(j.state)) return { text: 'Processing', cls: 'bg-indigo-100 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300', pulse: true };
      return {
        cleaned: { text: 'Ready', cls: 'bg-emerald-100 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300' },
        transcribed: { text: 'Raw transcript', cls: 'bg-amber-100 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300' },
        recorded: { text: 'Not transcribed', cls: 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300' },
        empty: { text: 'Empty', cls: 'bg-rose-100 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300' },
      }[s.status];
    },
    trackLabel(tracks) {
      return tracks.map((t) => ({ system: 'System audio', mic: 'Microphone', audio: 'Imported audio' }[t] ?? t)).join(' + ');
    },
    toast(text, kind = 'info', ms = 4500) {
      const id = Math.random().toString(36).slice(2);
      this.toasts.push({ id, text, kind });
      setTimeout(() => { this.toasts = this.toasts.filter((t) => t.id !== id); }, ms);
    },
  };
}
