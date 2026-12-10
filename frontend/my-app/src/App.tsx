import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import './App.css'

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || 'http://127.0.0.1:8000'

type AlertState = 'NO_EVENT' | 'SMOKE' | 'FIRE' | 'UNCERTAIN'
type FeedStatus = 'LIVE' | 'OFFLINE'

interface Camera {
  id: string
  name: string
  source: string
  sourceType: 'usb' | 'ip'
  status: FeedStatus
  state: AlertState
  alertActive: boolean
  confidence: number
  windowHits: number
  windowSize: number
  alarmDurationSec: number
  lastEvent: string
  fps: number
  latencyMs: number
  videoUrl: string
}

interface AlertEvent {
  id: string
  time: string
  camera: string
  state: Exclude<AlertState, 'NO_EVENT'>
  confidence: number
  alarmDurationSec: number
  message: string
  acknowledged: boolean
}

interface Metric {
  label: string
  value: string
  detail: string
  tone?: 'good' | 'warn' | 'neutral'
}

interface ApiStreamInfo {
  stream_id: string
  name: string
  source: string
  source_type: 'usb' | 'ip'
  status: 'LIVE' | 'OFFLINE'
  state: 'no_event' | 'smoke' | 'fire' | 'uncertain'
  alert_active: boolean
  confidence: number
  window_hits: number
  window_size: number
  alarm_duration_sec: number
  fps: number
  inference_latency_ms: number
  last_event: string | null
  video_url: string
}

interface ApiAlertEvent {
  stream_id: string
  frame_index: number
  timestamp_sec: number
  state: 'no_event' | 'smoke' | 'fire' | 'uncertain'
  active_class: string | null
  confidence: number
  alarm_duration_sec: number
  reason: string
}

interface ApiMetricsSummary {
  mode: 'mock' | 'live'
  precision: number
  recall: number
  f1: number
  ttd_sec: number | null
  fah_per_hour: number
  fah_ci_95: [number, number]
  inference_latency_ms: number
}

function toAlertState(s: string): AlertState {
  switch (s.toLowerCase()) {
    case 'smoke':
      return 'SMOKE'
    case 'fire':
      return 'FIRE'
    case 'uncertain':
      return 'UNCERTAIN'
    default:
      return 'NO_EVENT'
  }
}

function stateLabel(state: AlertState): string {
  switch (state) {
    case 'NO_EVENT':
      return 'No Event'
    case 'SMOKE':
      return 'Smoke'
    case 'FIRE':
      return 'Fire'
    case 'UNCERTAIN':
      return 'Uncertain'
  }
}

function stateTone(state: AlertState): string {
  switch (state) {
    case 'NO_EVENT':
      return 'tone-safe'
    case 'SMOKE':
      return 'tone-smoke'
    case 'FIRE':
      return 'tone-fire'
    case 'UNCERTAIN':
      return 'tone-uncertain'
  }
}

function formatPct(v: number): string {
  return `${Math.round(v * 100)}%`
}

function formatClock(d: Date): string {
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function App() {
  const [cameras, setCameras] = useState<Camera[]>([])
  const [selectedId, setSelectedId] = useState<string>('')
  const [alerts, setAlerts] = useState<AlertEvent[]>([])
  const [ackedIds, setAckedIds] = useState<Record<string, boolean>>({})
  const [filter, setFilter] = useState<'all' | 'active' | 'ack'>('all')
  const [now, setNow] = useState<Date>(new Date())
  const [backendOnline, setBackendOnline] = useState<boolean>(false)
  const [backendMode, setBackendMode] = useState<'mock' | 'live'>('mock')
  const [cudaReady, setCudaReady] = useState<boolean>(false)
  const [metricsSummary, setMetricsSummary] = useState<ApiMetricsSummary | null>(null)
  const [sourceInput, setSourceInput] = useState<string>('')
  const [connectBusy, setConnectBusy] = useState<boolean>(false)
  const [connectError, setConnectError] = useState<string | null>(null)
  const [alarmRinging, setAlarmRinging] = useState<boolean>(false)

  const prevActiveRef = useRef<Record<string, boolean>>({})
  const alarmTimerRef = useRef<number | null>(null)
  const alarmBeepRef = useRef<number | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)

  const stopAlarm = useCallback(() => {
    if (alarmTimerRef.current !== null) {
      window.clearTimeout(alarmTimerRef.current)
      alarmTimerRef.current = null
    }
    if (alarmBeepRef.current !== null) {
      window.clearInterval(alarmBeepRef.current)
      alarmBeepRef.current = null
    }
    setAlarmRinging(false)
  }, [])

  const triggerAlarm = useCallback(
    (durationSec: number) => {
      stopAlarm()
      setAlarmRinging(true)

      const playBeep = () => {
        try {
          const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
          if (!AudioCtx) return
          if (!audioCtxRef.current) {
            audioCtxRef.current = new AudioCtx()
          }
          const ctx = audioCtxRef.current
          if (ctx.state === 'suspended') {
            void ctx.resume()
          }
          const osc = ctx.createOscillator()
          const gain = ctx.createGain()
          osc.type = 'sawtooth'
          osc.frequency.setValueAtTime(880, ctx.currentTime)
          gain.gain.setValueAtTime(0.15, ctx.currentTime)
          gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35)
          osc.connect(gain)
          gain.connect(ctx.destination)
          osc.start()
          osc.stop(ctx.currentTime + 0.36)
        } catch {
          // Ignore browser autoplay restrictions if user hasn't interacted yet.
        }
      }

      playBeep()
      alarmBeepRef.current = window.setInterval(playBeep, 700)
      alarmTimerRef.current = window.setTimeout(() => {
        stopAlarm()
      }, durationSec * 1000)
    },
    [stopAlarm],
  )

  useEffect(() => {
    const t = window.setInterval(() => setNow(new Date()), 1000)
    return () => {
      window.clearInterval(t)
      stopAlarm()
    }
  }, [stopAlarm])

  const fetchBackendState = useCallback(async () => {
    try {
      const [healthRes, streamsRes, alertsRes, metricsRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/api/v1/streams`),
        fetch(`${API_BASE}/api/v1/alerts`),
        fetch(`${API_BASE}/api/v1/metrics/summary`),
      ])

      if (healthRes.ok) {
        const h = (await healthRes.json()) as { mode: 'mock' | 'live'; cuda: boolean }
        setBackendOnline(true)
        setBackendMode(h.mode)
        setCudaReady(h.cuda)
      }

      if (streamsRes.ok) {
        const rawStreams = (await streamsRes.json()) as ApiStreamInfo[]
        const mapped: Camera[] = rawStreams.map((s) => ({
          id: s.stream_id,
          name: s.name,
          source: s.source,
          sourceType: s.source_type,
          status: s.status,
          state: toAlertState(s.state),
          alertActive: s.alert_active,
          confidence: s.confidence,
          windowHits: s.window_hits,
          windowSize: s.window_size,
          alarmDurationSec: s.alarm_duration_sec,
          lastEvent: s.last_event ?? '—',
          fps: s.fps,
          latencyMs: s.inference_latency_ms,
          videoUrl: `${API_BASE}${s.video_url}`,
        }))

        // Trigger alarm on rising edge when any connected camera enters active alert.
        for (const cam of mapped) {
          const wasActive = prevActiveRef.current[cam.id] ?? false
          if (cam.alertActive && !wasActive) {
            triggerAlarm(cam.alarmDurationSec)
          }
          prevActiveRef.current[cam.id] = cam.alertActive
        }

        setCameras(mapped)
        setSelectedId((prev) => {
          if (mapped.length === 0) return ''
          return mapped.some((c) => c.id === prev) ? prev : mapped[0].id
        })
      }

      if (alertsRes.ok) {
        const rawAlerts = (await alertsRes.json()) as ApiAlertEvent[]
        const mappedAlerts: AlertEvent[] = rawAlerts
          .slice()
          .reverse()
          .map((a, idx) => {
            const id = `${a.stream_id}-${a.frame_index}-${idx}`
            return {
              id,
              time: `${a.timestamp_sec.toFixed(1)}s`,
              camera: a.stream_id,
              state: toAlertState(a.state) as Exclude<AlertState, 'NO_EVENT'>,
              confidence: a.confidence,
              alarmDurationSec: a.alarm_duration_sec,
              message: `${a.reason} (alarm ${a.alarm_duration_sec}s)`,
              acknowledged: Boolean(ackedIds[id]),
            }
          })
        setAlerts(mappedAlerts)
      }

      if (metricsRes.ok) {
        setMetricsSummary((await metricsRes.json()) as ApiMetricsSummary)
      }
    } catch {
      setBackendOnline(false)
    }
  }, [ackedIds, triggerAlarm])

  useEffect(() => {
    void fetchBackendState()
    const poll = window.setInterval(() => {
      void fetchBackendState()
    }, 1500)
    return () => window.clearInterval(poll)
  }, [fetchBackendState])

  async function handleScanCameras() {
    setConnectError(null)
    setConnectBusy(true)
    try {
      const res = await fetch(`${API_BASE}/api/v1/streams/scan`, { method: 'POST' })
      if (!res.ok) {
        setConnectError('USB camera scan failed.')
      }
      await fetchBackendState()
    } catch {
      setConnectError('Cannot reach backend at ' + API_BASE)
    } finally {
      setConnectBusy(false)
    }
  }

  async function handleConnectSource(e: React.FormEvent) {
    e.preventDefault()
    if (!sourceInput.trim()) return
    setConnectError(null)
    setConnectBusy(true)
    try {
      const res = await fetch(`${API_BASE}/api/v1/streams/connect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: sourceInput.trim() }),
      })
      if (!res.ok) {
        const err = (await res.json()) as { detail?: string }
        setConnectError(err.detail ?? 'Failed to connect source')
      } else {
        setSourceInput('')
      }
      await fetchBackendState()
    } catch {
      setConnectError('Cannot reach backend at ' + API_BASE)
    } finally {
      setConnectBusy(false)
    }
  }

  async function handleDisconnect(streamId: string) {
    try {
      await fetch(`${API_BASE}/api/v1/streams/${encodeURIComponent(streamId)}`, {
        method: 'DELETE',
      })
      await fetchBackendState()
    } catch {
      // Ignore network errors; next poll will reconcile.
    }
  }

  const selected = useMemo(
    () => cameras.find((c) => c.id === selectedId) ?? cameras[0] ?? null,
    [cameras, selectedId],
  )

  const counts = useMemo(() => {
    const fire = cameras.filter((c) => c.state === 'FIRE').length
    const smoke = cameras.filter((c) => c.state === 'SMOKE').length
    const uncertain = cameras.filter((c) => c.state === 'UNCERTAIN').length
    const online = cameras.filter((c) => c.status !== 'OFFLINE').length
    const meanLat =
      cameras.length > 0
        ? Math.round(cameras.reduce((acc, c) => acc + c.latencyMs, 0) / cameras.length)
        : 0
    return { fire, smoke, uncertain, online, total: cameras.length, meanLat }
  }, [cameras])

  const filteredAlerts = useMemo(() => {
    if (filter === 'active') return alerts.filter((a) => !a.acknowledged)
    if (filter === 'ack') return alerts.filter((a) => a.acknowledged)
    return alerts
  }, [alerts, filter])

  const metricsCards: Metric[] = useMemo(() => {
    const m = metricsSummary
    return [
      {
        label: 'Backend mode',
        value: backendOnline ? backendMode.toUpperCase() : 'OFFLINE',
        detail: cudaReady ? 'CUDA GPU ready' : 'CPU fallback',
        tone: backendOnline ? 'good' : 'warn',
      },
      {
        label: 'Recall',
        value: m ? m.recall.toFixed(2) : '—',
        detail: 'Target >= 0.90',
        tone: 'neutral',
      },
      {
        label: 'FAH (95% CI)',
        value: m ? m.fah_per_hour.toFixed(2) : '—',
        detail: m ? `[${m.fah_ci_95[0].toFixed(2)}, ${m.fah_ci_95[1].toFixed(2)}] / hr` : 'Poisson CI',
        tone: 'good',
      },
      {
        label: 'TTD (mean)',
        value: m && m.ttd_sec !== null ? `${m.ttd_sec.toFixed(1)} s` : '—',
        detail: 'Target 3–6 s',
        tone: 'neutral',
      },
      {
        label: 'Live latency',
        value: `${counts.meanLat} ms`,
        detail: 'Target < 80 ms / frame',
        tone: counts.meanLat < 80 ? 'good' : 'warn',
      },
      {
        label: 'Alarm duration',
        value: selected ? `${selected.alarmDurationSec} s` : '5 s',
        detail: '5s prototype · 120s default',
        tone: 'neutral',
      },
    ]
  }, [backendOnline, backendMode, cudaReady, metricsSummary, counts.meanLat, selected])

  function acknowledge(id: string) {
    setAckedIds((prev) => ({ ...prev, [id]: true }))
  }
  function acknowledgeAll() {
    const next: Record<string, boolean> = {}
    for (const a of alerts) next[a.id] = true
    setAckedIds((prev) => ({ ...prev, ...next }))
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
              <path d="M12 3c2.5 3 6 5.5 6 9.5a6 6 0 1 1-12 0c0-2.2 1-4 2.5-5.7.5 1.6 1.5 2.7 2.8 3.7C11 8.5 11 5.8 12 3Z" fill="url(#flame)" />
              <path d="M12 13c1.2 1.4 2.5 2.4 2.5 4a2.5 2.5 0 1 1-5 0c0-1 .5-1.8 1.2-2.7.2.8.6 1.3 1.3 1.8-.1-1 0-2 .0-3.1Z" fill="#FFE3A3" />
              <defs>
                <linearGradient id="flame" x1="12" y1="3" x2="12" y2="20" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#FFB454" />
                  <stop offset="1" stopColor="#FF5D5D" />
                </linearGradient>
              </defs>
            </svg>
          </div>
          <div className="brand-name">
            <span className="brand-title">CCTV Fire Vision</span>
            <span className="brand-sub">Dynamic multi-camera smoke &amp; fire detection</span>
          </div>
        </div>

        <div className="topbar-right">
          {alarmRinging && (
            <button type="button" className="btn-ack" onClick={stopAlarm}>
              Silence Alarm
            </button>
          )}
          <div className="system-pill">
            <span className={`dot ${backendOnline ? 'dot-live' : ''}`} aria-hidden="true"></span>
            <span className="system-pill-label">Backend</span>
            <span className="system-pill-value">{backendOnline ? 'Connected' : 'Offline'}</span>
          </div>
          <div className="clock" aria-label="Current time">
            <span className="clock-label">Local time</span>
            <span className="clock-value mono">{formatClock(now)}</span>
          </div>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="sidebar-section sidebar-section-cameras">
            <div className="section-head">
              <p className="nav-label">Connected Cameras</p>
              <span className="count-pill">{counts.online} active</span>
            </div>

            {cameras.length === 0 ? (
              <p className="panel-sub" style={{ padding: '8px 4px' }}>
                No cameras connected yet.
              </p>
            ) : (
              <ul className="camera-list">
                {cameras.map((cam) => (
                  <li key={cam.id}>
                    <button
                      type="button"
                      className={`camera-item ${selected?.id === cam.id ? 'selected' : ''}`}
                      onClick={() => setSelectedId(cam.id)}
                    >
                      <span className={`status-dot status-${cam.status.toLowerCase()}`} aria-hidden="true"></span>
                      <span className="camera-item-main">
                        <span className="camera-item-name">{cam.name}</span>
                        <span className="camera-item-id mono">{cam.id} · src={cam.source}</span>
                      </span>
                      <span className={`state-pill ${stateTone(cam.state)}`}>{stateLabel(cam.state)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}

            <div style={{ marginTop: '12px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <button
                type="button"
                className="btn-ghost"
                onClick={handleScanCameras}
                disabled={connectBusy}
              >
                {connectBusy ? 'Scanning...' : 'Scan USB Cameras'}
              </button>
              <form onSubmit={handleConnectSource} style={{ display: 'flex', gap: '6px' }}>
                <input
                  type="text"
                  value={sourceInput}
                  onChange={(e) => setSourceInput(e.target.value)}
                  placeholder="0, 1, http://ip:8080/video, rtsp://..."
                  style={{ flex: 1, minWidth: 0, padding: '6px 8px', borderRadius: '6px', border: '1px solid #334155', background: '#0f172a', color: '#f8fafc', fontSize: '12px' }}
                />
                <button type="submit" className="btn-ack" disabled={connectBusy}>
                  Add
                </button>
              </form>
              {connectError && (
                <p className="tone-fire-text" style={{ fontSize: '12px', margin: 0 }}>{connectError}</p>
              )}
            </div>
          </div>

          <div className="sidebar-foot">
            <p className="sidebar-foot-label">Pipeline</p>
            <p className="sidebar-foot-value">YOLO11s + N-of-M PersistenceGate</p>
            <p className="sidebar-foot-meta">640×640 · 2 FPS · 3-of-5 gate · 5s proto alarm</p>
          </div>
        </aside>

        <main className="main">
          <div className="page-head">
            <div>
              <p className="eyebrow">Monitoring / Live overview</p>
              <h1 className="page-title">Live monitoring</h1>
              <p className="page-sub">
                Dynamic slots: only connected cameras appear below.
              </p>
            </div>
            <div className="page-head-actions">
              <span className="meta-chip"><span className="meta-label">Model</span><span className="meta-value mono">yolo11s_fire_smoke.pt</span></span>
              <span className="meta-chip"><span className="meta-label">Gate</span><span className="meta-value mono">3-of-5</span></span>
              <span className="meta-chip"><span className="meta-label">Alarm</span><span className="meta-value mono">{selected ? `${selected.alarmDurationSec}s` : '5s'}</span></span>
            </div>
          </div>

          <section className="summary-strip" aria-label="Status summary">
            <div className="summary-card">
              <p className="summary-label">Active alerts</p>
              <p className="summary-value tone-fire-text">{counts.fire + counts.smoke}</p>
              <p className="summary-detail">{counts.fire} fire · {counts.smoke} smoke</p>
            </div>
            <div className="summary-card">
              <p className="summary-label">Uncertain (logged)</p>
              <p className="summary-value tone-uncertain-text">{counts.uncertain}</p>
              <p className="summary-detail">Reserved for Phase 2 sigma routing</p>
            </div>
            <div className="summary-card">
              <p className="summary-label">Cameras connected</p>
              <p className="summary-value">{counts.online}</p>
              <p className="summary-detail">Dynamic camera slots</p>
            </div>
            <div className="summary-card">
              <p className="summary-label">Mean inference</p>
              <p className="summary-value">{counts.meanLat}<span className="summary-unit">ms</span></p>
              <p className="summary-detail">Target &lt; 80 ms / frame</p>
            </div>
          </section>

          <div className="content-grid">
            <section className="panel panel-feed">
              {selected ? (
                <>
                  <div className="panel-head">
                    <div>
                      <div className="panel-title-row">
                        <h2 className="panel-title">{selected.name}</h2>
                        <span className={`state-pill ${stateTone(selected.state)}`}>{stateLabel(selected.state)}</span>
                      </div>
                      <p className="panel-sub mono">{selected.id} · source={selected.source}</p>
                    </div>
                    <div className="panel-head-right" style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                      <span className={`live-badge ${selected.status === 'LIVE' ? 'is-live' : ''}`}>
                        <span className="live-badge-dot" aria-hidden="true"></span>
                        {selected.status}
                      </span>
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => handleDisconnect(selected.id)}
                      >
                        Disconnect
                      </button>
                    </div>
                  </div>

                  <div className="feed">
                    <div className="feed-media" style={{ position: 'relative' }}>
                      <img
                        key={selected.id}
                        src={selected.videoUrl}
                        alt={`${selected.name} live stream`}
                        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', display: 'block', zIndex: 1 }}
                      />
                      <div className="feed-overlay-top">
                        <span className="feed-tag">{selected.id}</span>
                        <span className="feed-tag">{selected.sourceType.toUpperCase()}</span>
                        <span className="feed-tag feed-tag-right mono">{formatClock(now)}</span>
                      </div>
                      <div className="feed-overlay-bottom">
                        <span className="feed-tag">{selected.fps.toFixed(1)} FPS</span>
                        <span className="feed-tag">{selected.latencyMs} ms</span>
                        <span className="feed-tag">N-of-M {selected.windowHits}/{selected.windowSize}</span>
                      </div>
                    </div>
                  </div>

                  <div className="feed-footer">
                    <div className="feed-stat">
                      <span className="feed-stat-label">Confidence</span>
                      <span className="feed-stat-value mono">{formatPct(selected.confidence)}</span>
                    </div>
                    <div className="feed-stat">
                      <span className="feed-stat-label">Window hits</span>
                      <span className="feed-stat-value mono">{selected.windowHits} / {selected.windowSize}</span>
                    </div>
                    <div className="feed-stat">
                      <span className="feed-stat-label">Last alert</span>
                      <span className="feed-stat-value mono">{selected.lastEvent}</span>
                    </div>
                    <div className="feed-stat">
                      <span className="feed-stat-label">Gate state</span>
                      <span className={`feed-stat-value ${stateTone(selected.state)}-text`}>{stateLabel(selected.state)}</span>
                    </div>
                  </div>
                </>
              ) : (
                <div className="feed" style={{ minHeight: '320px', display: 'flex', alignItems: 'center', justifyContent: 'center', flexDirection: 'column', gap: '12px', padding: '24px' }}>
                  <p className="feed-offline-title">No cameras connected</p>
                  <p className="feed-offline-sub" style={{ textAlign: 'center', maxWidth: '420px' }}>
                    Connect your mobile camera (DroidCam / Iriun USB index <code>1</code> or IP Webcam URL <code>http://&lt;phone-ip&gt;:8080/video</code>) or click <strong>Scan USB Cameras</strong> in the sidebar.
                  </p>
                  <button type="button" className="btn-ack" onClick={handleScanCameras} disabled={connectBusy}>
                    {connectBusy ? 'Scanning...' : 'Scan USB Cameras'}
                  </button>
                </div>
              )}
            </section>

            <section className="panel panel-alerts">
              <div className="panel-head">
                <div>
                  <h2 className="panel-title">Alert feed</h2>
                  <p className="panel-sub">Confirmed detections from PersistenceGate.</p>
                </div>
                <button type="button" className="btn-ghost" onClick={acknowledgeAll}>Acknowledge all</button>
              </div>

              <div className="alert-filters">
                <button type="button" className={`filter-chip ${filter === 'all' ? 'active' : ''}`} onClick={() => setFilter('all')}>All</button>
                <button type="button" className={`filter-chip ${filter === 'active' ? 'active' : ''}`} onClick={() => setFilter('active')}>Active</button>
                <button type="button" className={`filter-chip ${filter === 'ack' ? 'active' : ''}`} onClick={() => setFilter('ack')}>Acknowledged</button>
              </div>

              <ul className="alert-list">
                {filteredAlerts.length === 0 ? (
                  <li className="alert-item">
                    <div className="alert-body">
                      <p className="alert-msg">No confirmed alerts yet.</p>
                    </div>
                  </li>
                ) : (
                  filteredAlerts.map((a) => (
                    <li key={a.id} className={`alert-item ${a.acknowledged ? 'is-ack' : ''}`}>
                      <div className={`alert-indicator ${stateTone(a.state)}`} aria-hidden="true"></div>
                      <div className="alert-body">
                        <div className="alert-top">
                          <span className={`alert-state ${stateTone(a.state)}-text`}>{stateLabel(a.state)}</span>
                          <span className="alert-time mono">{a.time}</span>
                        </div>
                        <p className="alert-msg">{a.message}</p>
                        <div className="alert-meta">
                          <span className="mono">{a.camera}</span>
                          <span className="meta-sep" aria-hidden="true">·</span>
                          <span className="mono">{formatPct(a.confidence)}</span>
                        </div>
                      </div>
                      <div className="alert-action">
                        {a.acknowledged ? (
                          <span className="ack-label">Ack&apos;d</span>
                        ) : (
                          <button type="button" className="btn-ack" onClick={() => acknowledge(a.id)} aria-label={`Acknowledge ${a.id}`}>Ack</button>
                        )}
                      </div>
                    </li>
                  ))
                )}
              </ul>
            </section>
          </div>

          <section className="panel panel-metrics">
            <div className="panel-head">
              <div>
                <h2 className="panel-title">Model &amp; system telemetry</h2>
                <p className="panel-sub">Live backend status and Phase 1 evaluation metrics.</p>
              </div>
            </div>
            <div className="metrics-grid">
              {metricsCards.map((m) => (
                <div key={m.label} className="metric-card">
                  <p className="metric-label">{m.label}</p>
                  <p className={`metric-value ${m.tone === 'good' ? 'metric-good' : ''}`}>{m.value}</p>
                  <p className="metric-detail">{m.detail}</p>
                </div>
              ))}
            </div>
          </section>

          <footer className="footer">
            <p>Phase 1 detection engine · Dynamic camera slots · 3-of-5 PersistenceGate</p>
            <p className="mono dim">cctv-fire-vision</p>
          </footer>
        </main>
      </div>
    </div>
  )
}

export default App
