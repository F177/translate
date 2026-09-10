import { AudioLines, Mic2, Sparkles, UserSquare2, Zap } from 'lucide-react'
import { useEffect, useState } from 'react'
import './App.css'
import type { AppConfig } from './api'
import { getConfig } from './api'
import QuickDubPage from './pages/QuickDubPage'
import TextToSpeechPage from './pages/TextToSpeechPage'
import VoiceAssignmentPage from './pages/VoiceAssignmentPage'
import VoiceCloningPage from './pages/VoiceCloningPage'
import VoiceStudioPage from './pages/VoiceStudioPage'

type Tab = 'assign' | 'studio' | 'quick' | 'tts' | 'clone'

const TABS: { id: Tab; label: string; icon: typeof Mic2; title: string }[] = [
  { id: 'assign', label: 'Assign', icon: Mic2, title: 'Voice Assignment' },
  { id: 'studio', label: 'Studio', icon: Sparkles, title: 'Voice Studio' },
  { id: 'quick', label: 'Quick Dub', icon: Zap, title: 'Quick Dub' },
  { id: 'tts', label: 'Text→Speech', icon: AudioLines, title: 'Text to Speech' },
  { id: 'clone', label: 'Cloning', icon: UserSquare2, title: 'Voice Cloning' },
]

function App() {
  const [tab, setTab] = useState<Tab>('assign')
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [configError, setConfigError] = useState<string | null>(null)

  useEffect(() => {
    getConfig()
      .then(setConfig)
      .catch((e) => setConfigError(String(e)))
  }, [])

  const active = TABS.find((t) => t.id === tab)!

  return (
    <div className="app-shell">
      <nav className="sidebar">
        <div className="sidebar-logo">
          <Mic2 size={20} />
        </div>
        {TABS.map((t) => {
          const Icon = t.icon
          return (
            <button
              key={t.id}
              className={`sidebar-nav-item${tab === t.id ? ' active' : ''}`}
              onClick={() => setTab(t.id)}
              title={t.title}
            >
              <Icon size={18} />
              {t.label}
            </button>
          )
        })}
      </nav>

      <div className="main-area">
        <header className="topbar">
          <span className="topbar-title">{active.title}</span>
          <span className="topbar-badge">VoxCPM2 &middot; Local &middot; Offline</span>
        </header>

        <div className="content-scroll">
          {configError && (
            <div className="error-banner">
              Could not reach the backend at /api/config: {configError}. Is the FastAPI server
              running on port 8000?
            </div>
          )}
          {!config && !configError && <div className="field-label">Loading...</div>}

          {config && (
            <>
              {/* Every page stays mounted once visited -- switching tabs only hides the
                  others, so in-progress uploads/transcriptions/edits on a page survive
                  navigating away and back instead of being wiped by an unmount. */}
              <div hidden={tab !== 'assign'}>
                <VoiceAssignmentPage config={config} />
              </div>
              <div hidden={tab !== 'studio'}>
                <VoiceStudioPage />
              </div>
              <div hidden={tab !== 'quick'}>
                <QuickDubPage config={config} />
              </div>
              <div hidden={tab !== 'tts'}>
                <TextToSpeechPage />
              </div>
              <div hidden={tab !== 'clone'}>
                <VoiceCloningPage />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

export default App
