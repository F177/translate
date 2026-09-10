import { PlusCircle, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { CustomVoice } from '../api'
import { listVoices, usePollingTask, voicePreviews } from '../api'
import TaskProgress from './TaskProgress'

interface VoicePreviewPanelProps {
  voicePresets: string[]
  onInsertVoice: (voice: string) => void
}

export default function VoicePreviewPanel({ voicePresets, onInsertVoice }: VoicePreviewPanelProps) {
  const [taskId, setTaskId] = useState<string | null>(null)
  const task = usePollingTask<Record<string, string>>(taskId)
  const previews = task?.status === 'done' ? task.result ?? {} : {}
  const [customVoices, setCustomVoices] = useState<CustomVoice[]>([])

  useEffect(() => {
    listVoices()
      .then(({ voices }) => setCustomVoices(voices))
      .catch(() => {
        /* Voice Studio is reachable separately; a failed fetch here just means no custom voices show up yet. */
      })
  }, [])

  const load = async () => {
    const { taskId: id } = await voicePreviews()
    setTaskId(id)
  }

  const entries: { key: string; label: string }[] = [
    ...voicePresets.map((v) => ({ key: v, label: v })),
    ...customVoices.map((v) => ({ key: v.key, label: `${v.name} [${v.key}]` })),
  ]

  return (
    <div className="col">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span className="field-label">Voice palette</span>
        <button className="ghost" onClick={load} disabled={task?.status === 'running' || task?.status === 'pending'}>
          <RefreshCw size={13} />
          {Object.keys(previews).length > 0 ? 'Regenerate previews' : 'Generate previews'}
        </button>
      </div>
      <TaskProgress task={task} />
      <div className="col" style={{ gap: 6 }}>
        {entries.map(({ key, label }) => (
          <div key={key} className="voice-chip">
            <span className="voice-chip-label">{label}</span>
            {previews[key] ? (
              <audio controls src={previews[key]} />
            ) : (
              <span className="field-label" style={{ flex: 1 }}>
                not generated yet
              </span>
            )}
            <button className="ghost" onClick={() => onInsertVoice(key)} style={{ padding: '4px 8px' }}>
              <PlusCircle size={13} />
              Insert
            </button>
          </div>
        ))}
      </div>
    </div>
  )
}
