import { Zap } from 'lucide-react'
import { useState } from 'react'
import type { AppConfig } from '../api'
import { quickDub, uploadVideo, usePollingTask } from '../api'
import TaskProgress from '../components/TaskProgress'

interface QuickDubResult {
  transcript: string
  translated: string
  audioUrl: string
}

export default function QuickDubPage({ config }: { config: AppConfig }) {
  const [videoId, setVideoId] = useState<string | null>(null)
  const [targetLang, setTargetLang] = useState(config.targetLanguages[0] ?? 'pt')
  const [taskId, setTaskId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const task = usePollingTask<QuickDubResult>(taskId)

  const handleUpload = async (file: File) => {
    setError(null)
    try {
      const { videoId: id } = await uploadVideo(file)
      setVideoId(id)
    } catch (e) {
      setError(String(e))
    }
  }

  const run = async () => {
    if (!videoId) return
    setError(null)
    try {
      const { taskId: id } = await quickDub(videoId, targetLang)
      setTaskId(id)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="panel" style={{ maxWidth: 680 }}>
      <div className="panel-header">
        <Zap size={14} />
        Quick Dub
      </div>
      <div className="panel-body col">
        <span className="field-label">
          One-shot narrator dub: transcribe, translate, and synthesize the whole video as a single
          voice, with no per-speaker tagging. Good for a fast preview.
        </span>
        <div className="row wrap">
          <input
            type="file"
            accept="video/*"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) handleUpload(file)
            }}
          />
          <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
            {config.targetLanguages.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
          <button className="primary" onClick={run} disabled={!videoId}>
            <Zap size={14} />
            Dub it
          </button>
        </div>
        {error && <div className="error-banner">{error}</div>}
        <TaskProgress task={task} />
        {task?.status === 'done' && task.result && (
          <div className="col">
            <div className="field-label">Translated transcript</div>
            <textarea readOnly value={task.result.translated} rows={6} style={{ width: '100%' }} />
            <audio controls src={task.result.audioUrl} style={{ width: '100%' }} />
          </div>
        )}
      </div>
    </div>
  )
}
