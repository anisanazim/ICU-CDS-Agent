import { useState, useEffect, useRef, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'

// ─── API helper ────────────────────────────────────────────────────────────
const API = {
  base: '/api',
  token: () => localStorage.getItem('icu_token'),
  headers: () => ({
    'Content-Type': 'application/json',
    ...(API.token() ? { Authorization: `Bearer ${API.token()}` } : {}),
  }),
  post: (path, body) =>
    fetch(`${API.base}${path}`, { method: 'POST', headers: API.headers(), body: JSON.stringify(body) }),
  get: (path) =>
    fetch(`${API.base}${path}`, { method: 'GET', headers: API.headers() }),
}

// ─── Confidence badge ───────────────────────────────────────────────────────
function ConfidenceBadge({ level, score, escalation }) {
  const cfg = {
    HIGH:     { icon: '✅', label: 'High Confidence',     cls: 'badge-high' },
    MODERATE: { icon: '⚠️', label: 'Moderate Confidence', cls: 'badge-moderate' },
    LOW:      { icon: '🚨', label: 'Low — Escalate',       cls: 'badge-low' },
  }
  const { icon, label, cls } = cfg[level] || cfg.MODERATE
  return (
    <div className={`conf-badge ${cls}`}>
      <span className="badge-icon">{icon}</span>
      <span className="badge-label">{label}</span>
      <span className="badge-score">{(score * 100).toFixed(0)}%</span>
      {escalation && <span className="badge-escalate">HUMAN REVIEW REQUIRED</span>}
    </div>
  )
}

// ─── Sources panel ─────────────────────────────────────────────────────────
function SourcesPanel({ citations }) {
  const [open, setOpen] = useState(null)
  if (!citations?.length) return <div className="sources-empty">No sources retrieved</div>

  const typeIcon = { guideline: '📋', patient_record: '📊', clinical_note: '📝', radiology: '🫁', web: '🌐' }
  const typeColor = { guideline: '#2a7de1', patient_record: '#1d9e75', clinical_note: '#8b5cf6', radiology: '#f59e0b', web: '#6b7280' }

  return (
    <div className="sources-list">
      {citations.map((c, i) => (
        <div key={i} className="source-item" onClick={() => setOpen(open === i ? null : i)}>
          <div className="source-header">
            <span className="source-icon" style={{ color: typeColor[c.doc_type] }}>
              {typeIcon[c.doc_type] || '📄'}
            </span>
            <span className="source-name">{c.source.replace(/_/g, ' ').replace(/\.(pdf|docx|xlsx|txt|png)$/, '')}</span>
            <div className="source-score-bar">
              <div className="source-score-fill" style={{ width: `${Math.round(c.score * 100)}%`, background: typeColor[c.doc_type] }} />
            </div>
            <span className="source-score-num">{(c.score * 100).toFixed(0)}%</span>
          </div>
          <div className={`source-tag ${c.doc_type}`}>{c.doc_type.replace('_', ' ')}</div>
          {open === i && <div className="source-excerpt">{c.excerpt}</div>}
        </div>
      ))}
    </div>
  )
}

// ─── Reasoning trace ───────────────────────────────────────────────────────
function ReasoningTrace({ trace }) {
  const [open, setOpen] = useState(false)
  if (!trace?.length) return null
  const nodeColors = {
    query_router: '#6366f1', retriever: '#0ea5e9', cross_referencer: '#10b981',
    web_search: '#f59e0b', confidence_scorer: '#ef4444', response_generator: '#8b5cf6',
    error: '#dc2626',
  }
  return (
    <div className="trace-container">
      <button className="trace-toggle" onClick={() => setOpen(!open)}>
        {open ? '▼' : '▶'} Show reasoning ({trace.length} nodes)
      </button>
      {open && (
        <div className="trace-body">
          {trace.map((step, i) => (
            <div key={i} className="trace-step">
              <div className="trace-node" style={{ background: nodeColors[step.node] || '#6b7280' }}>
                {step.node}
              </div>
              <div className="trace-content">
                <div className="trace-action">{step.action}</div>
                <div className="trace-detail">{step.detail}</div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Single message bubble ─────────────────────────────────────────────────
function MessageBubble({ msg, onSelectCitations }) {
  const isUser = msg.role === 'user'
  return (
    <div className={`msg-row ${isUser ? 'msg-user' : 'msg-assistant'}`}>
      <div className="msg-avatar">{isUser ? '👤' : '🏥'}</div>
      <div className="msg-content">
        {!isUser && msg.confidence_level && (
          <ConfidenceBadge
            level={msg.confidence_level}
            score={msg.confidence_score || 0.5}
            escalation={msg.escalation_flag}
          />
        )}
        <div className="msg-bubble">
          {isUser
            ? <p>{msg.content}</p>
            : <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
          }
        </div>
        {!isUser && msg.citations?.length > 0 && (
          <button className="view-sources-btn" onClick={() => onSelectCitations(msg.citations)}>
            📚 {msg.citations.length} source{msg.citations.length !== 1 ? 's' : ''}
          </button>
        )}
        {!isUser && msg.reasoning_trace && <ReasoningTrace trace={msg.reasoning_trace} />}
      </div>
    </div>
  )
}

// ─── Voice input ────────────────────────────────────────────────────────────
function useVoiceInput(onTranscript) {
  const [listening, setListening] = useState(false)
  const recRef = useRef(null)

  const toggle = useCallback(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SR) { alert('Voice input not supported in this browser'); return }
    if (listening) {
      recRef.current?.stop(); setListening(false); return
    }
    const rec = new SR()
    rec.lang = 'en-US'; rec.continuous = false; rec.interimResults = false
    rec.onresult = (e) => onTranscript(e.results[0][0].transcript)
    rec.onend = () => setListening(false)
    rec.start(); recRef.current = rec; setListening(true)
  }, [listening, onTranscript])

  return { listening, toggle }
}

// ─── Login / Register screen ───────────────────────────────────────────────
function AuthScreen({ onAuth }) {
  const [mode, setMode] = useState('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const submit = async (e) => {
    e.preventDefault(); setError(''); setLoading(true)
    try {
      let res
      if (mode === 'login') {
        const form = new URLSearchParams({ username, password })
        res = await fetch('/api/auth/login', { method: 'POST', body: form })
      } else {
        res = await fetch('/api/auth/register', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, password }),
        })
      }
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Auth failed')
      localStorage.setItem('icu_token', data.access_token)
      onAuth(data.username)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="auth-screen">
      <div className="auth-card">
        <div className="auth-logo">🏥</div>
        <h1 className="auth-title">ICU CDS Agent</h1>
        <p className="auth-sub">Clinical Decision Support System</p>
        <div className="auth-tabs">
          <button className={mode === 'login' ? 'active' : ''} onClick={() => setMode('login')}>Sign In</button>
          <button className={mode === 'register' ? 'active' : ''} onClick={() => setMode('register')}>Register</button>
        </div>
        <form onSubmit={submit} className="auth-form">
          <input
            type="text" placeholder="Username" value={username}
            onChange={e => setUsername(e.target.value)} required autoFocus
          />
          <input
            type="password" placeholder="Password" value={password}
            onChange={e => setPassword(e.target.value)} required
          />
          {error && <div className="auth-error">{error}</div>}
          <button type="submit" disabled={loading} className="auth-submit">
            {loading ? 'Loading...' : mode === 'login' ? 'Sign In' : 'Create Account'}
          </button>
        </form>
        <p className="auth-hint">Demo: register any username/password to get started</p>
      </div>
    </div>
  )
}

// ─── Patient selector ───────────────────────────────────────────────────────
function PatientSelector({ patients, onSelect }) {
  return (
    <div className="patient-select-screen">
      <div className="patient-select-card">
        <h2>Select Patient</h2>
        <p>Choose a patient to scope this session. All queries will be filtered to this patient's records and clinical guidelines.</p>
        <div className="patient-grid">
          {patients.map(p => (
            <button key={p.id} className="patient-card" onClick={() => onSelect(p)}>
              <div className="patient-card-id">{p.id}</div>
              <div className="patient-card-name">{p.name}</div>
              <div className="patient-card-dx">{p.diagnosis}</div>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

// ─── Quick prompts ──────────────────────────────────────────────────────────
const QUICK_PROMPTS = [
  { label: '🧪 Lactate trend', text: 'What is the current lactate trend for this patient and what does it indicate?' },
  { label: '💊 Vasopressor', text: 'What vasopressor strategy is recommended for this patient based on current hemodynamics?' },
  { label: '⚕️ Sepsis criteria', text: 'Does this patient meet septic shock criteria based on their current vitals and labs?' },
  { label: '🫁 PEEP guidance', text: 'What PEEP settings are recommended based on the ARDS guidelines?' },
]

// ─── Main App ───────────────────────────────────────────────────────────────
export default function App() {
  const [username, setUsername] = useState(null)
  const [patient, setPatient] = useState(null)
  const [patients, setPatients] = useState([])
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sessionId] = useState(() => crypto.randomUUID())
  const [activeCitations, setActiveCitations] = useState([])
  const bottomRef = useRef(null)
  const { listening, toggle: toggleVoice } = useVoiceInput(setInput)

  // Check existing auth
  useEffect(() => {
    const token = localStorage.getItem('icu_token')
    if (token) {
      try {
        const payload = JSON.parse(atob(token.split('.')[1]))
        if (payload.exp * 1000 > Date.now()) setUsername(payload.username)
        else localStorage.removeItem('icu_token')
      } catch { localStorage.removeItem('icu_token') }
    }
  }, [])

  // Load patients after auth
  useEffect(() => {
    if (!username) return
    API.get('/patients').then(r => r.json()).then(d => setPatients(d.patients || []))
  }, [username])

  // Auto-scroll
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendMessage = async (text) => {
    const query = text || input.trim()
    if (!query || loading) return
    setInput('')

    const userMsg = { role: 'user', content: query }
    setMessages(prev => [...prev, userMsg])
    setLoading(true)

    try {
      const res = await API.post('/chat', {
        message: query,
        session_id: sessionId,
        patient_id: patient?.id || null,
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Request failed')

      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.response,
        confidence_level: data.confidence_level,
        confidence_score: data.confidence_score,
        escalation_flag: data.escalation_flag,
        citations: data.citations,
        reasoning_trace: data.reasoning_trace,
      }])
      // Auto-show citations for this response
      if (data.citations?.length) setActiveCitations(data.citations)
    } catch (err) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `⚠️ Error: ${err.message}`,
        confidence_level: 'LOW',
      }])
    } finally {
      setLoading(false)
    }
  }

  const logout = () => {
    localStorage.removeItem('icu_token')
    setUsername(null); setPatient(null); setMessages([])
  }

  // ── Auth gate
  if (!username) return <AuthScreen onAuth={setUsername} />

  // ── Patient gate
  if (!patient) return <PatientSelector patients={patients} onSelect={setPatient} />

  // ── Main dashboard
  return (
    <div className="app">
      {/* ── Left sidebar ── */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-logo">🏥</div>
          <div>
            <div className="sidebar-title">ICU CDS Agent</div>
            <div className="sidebar-user">@{username}</div>
          </div>
        </div>

        {/* Patient context card */}
        <div className="patient-context-card">
          <div className="pcc-label">ACTIVE PATIENT</div>
          <div className="pcc-id">{patient.id}</div>
          <div className="pcc-name">{patient.name}</div>
          <div className="pcc-dx">{patient.diagnosis}</div>
          <button className="pcc-change" onClick={() => setPatient(null)}>Change Patient</button>
        </div>

        {/* Quick prompts */}
        <div className="quick-prompts">
          <div className="qp-label">Quick Queries</div>
          {QUICK_PROMPTS.map((qp, i) => (
            <button key={i} className="qp-btn" onClick={() => sendMessage(qp.text)}>
              {qp.label}
            </button>
          ))}
        </div>

        <div className="sidebar-footer">
          <button className="logout-btn" onClick={logout}>Sign Out</button>
        </div>
      </aside>

      {/* ── Center chat panel ── */}
      <main className="chat-panel">
        <div className="chat-header">
          <div className="chat-header-info">
            <span className="chat-header-label">Clinical Session</span>
            <span className="chat-header-session">{sessionId.slice(0, 8)}</span>
          </div>
          <div className="confidence-legend">
            <span className="cl-item cl-high">✅ High</span>
            <span className="cl-item cl-mod">⚠️ Moderate</span>
            <span className="cl-item cl-low">🚨 Escalate</span>
          </div>
        </div>

        <div className="messages-area">
          {messages.length === 0 && (
            <div className="empty-state">
              <div className="empty-icon">🩺</div>
              <div className="empty-title">ICU Clinical Decision Support</div>
              <div className="empty-sub">
                Ask clinical questions about {patient.name}.<br/>
                Responses are grounded in ICU guidelines and patient records.
              </div>
            </div>
          )}
          {messages.map((msg, i) => (
            <MessageBubble key={i} msg={msg} onSelectCitations={setActiveCitations} />
          ))}
          {loading && (
            <div className="msg-row msg-assistant">
              <div className="msg-avatar">🏥</div>
              <div className="msg-bubble loading-bubble">
                <span className="loading-dot" />
                <span className="loading-dot" />
                <span className="loading-dot" />
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <div className="input-area">
          <div className="input-row">
            <button
              className={`voice-btn ${listening ? 'voice-active' : ''}`}
              onClick={toggleVoice}
              title="Voice input"
            >
              🎙️
            </button>
            <textarea
              className="chat-input"
              placeholder={`Ask a clinical question about ${patient.name}...`}
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage() }
              }}
              rows={2}
            />
            <button
              className="send-btn"
              onClick={() => sendMessage()}
              disabled={loading || !input.trim()}
            >
              Send
            </button>
          </div>
          <div className="input-hint">Enter to send · Shift+Enter for new line · 🎙️ for voice</div>
        </div>
      </main>

      {/* ── Right sources panel ── */}
      <aside className="sources-panel">
        <div className="sp-header">📚 Sources & Citations</div>
        <SourcesPanel citations={activeCitations} />
      </aside>
    </div>
  )
}
