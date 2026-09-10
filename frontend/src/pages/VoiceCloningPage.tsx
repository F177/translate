import { Play, UserSquare2 } from 'lucide-react'
import { useState } from 'react'
import { usePollingTask, voiceClone } from '../api'
import TaskProgress from '../components/TaskProgress'

export default function VoiceCloningPage() {
  const [text, setText] = useState('')
  const [referenceTranscript, setReferenceTranscript] = useState('')
  const [referenceAudio, setReferenceAudio] = useState<File | null>(null)
  const [taskId, setTaskId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const task = usePollingTask<{ audioUrl: string }>(taskId)

  const run = async () => {
    if (!referenceAudio) return
    setError(null)
    try {
      const { taskId: id } = await voiceClone(text, referenceTranscript, referenceAudio)
      setTaskId(id)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="panel" style={{ maxWidth: 680 }}>
      <div className="panel-header">
        <UserSquare2 size={14} />
        Voice Cloning
      </div>
      <div className="panel-body col">
        <span className="field-label">
          Clone a voice from a short reference clip. Add the reference's exact transcript for best
          results (VoxCPM2 uses it to lock onto the speaker's voice more precisely); leave it blank
          for a looser clone from audio alone.
        </span>
        <div className="col">
          <span className="field-label">Reference audio</span>
          <input
            type="file"
            accept="audio/*"
            onChange={(e) => setReferenceAudio(e.target.files?.[0] ?? null)}
          />
        </div>
        <div className="col">
          <span className="field-label">Reference transcript (optional, recommended)</span>
          <textarea
            value={referenceTranscript}
            onChange={(e) => setReferenceTranscript(e.target.value)}
            rows={3}
            style={{ width: '100%' }}
          />
        </div>
        <div className="col">
          <span className="field-label">Text to speak in the cloned voice</span>
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={5} style={{ width: '100%' }} />
        </div>
        <button className="primary" onClick={run} disabled={!text.trim() || !referenceAudio}>
          <Play size={14} />
          Generate
        </button>
        {error && <div className="error-banner">{error}</div>}
        <TaskProgress task={task} />
        {task?.status === 'done' && task.result && (
          <audio controls src={task.result.audioUrl} style={{ width: '100%' }} />
        )}
      </div>
    </div>
  )
}
