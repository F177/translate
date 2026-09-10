import { AudioLines, Play } from 'lucide-react'
import { useState } from 'react'
import { textToSpeech, usePollingTask } from '../api'
import TaskProgress from '../components/TaskProgress'

export default function TextToSpeechPage() {
  const [text, setText] = useState('')
  const [voiceDescription, setVoiceDescription] = useState('')
  const [taskId, setTaskId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const task = usePollingTask<{ audioUrl: string }>(taskId)

  const run = async () => {
    setError(null)
    try {
      const { taskId: id } = await textToSpeech(text, voiceDescription)
      setTaskId(id)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="panel" style={{ maxWidth: 680 }}>
      <div className="panel-header">
        <AudioLines size={14} />
        Text to Speech
      </div>
      <div className="panel-body col">
        <span className="field-label">
          Generate speech for arbitrary text. Optionally describe a voice (e.g. "a tense old man's
          voice, whispering") to steer VoxCPM2's voice design instead of using the default voice.
        </span>
        <div className="col">
          <span className="field-label">Text</span>
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={5} style={{ width: '100%' }} />
        </div>
        <div className="col">
          <span className="field-label">Voice description (optional)</span>
          <input
            value={voiceDescription}
            onChange={(e) => setVoiceDescription(e.target.value)}
            style={{ width: '100%' }}
          />
        </div>
        <button className="primary" onClick={run} disabled={!text.trim()}>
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
