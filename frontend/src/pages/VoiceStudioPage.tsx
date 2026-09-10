import { Layers, Play, Save, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { CustomVoice } from '../api'
import { deleteVoice, listVoices, saveVoice, usePollingTask, voiceSample } from '../api'
import TaskProgress from '../components/TaskProgress'

const PREVIEW_TEXT_PLACEHOLDER = 'Esta e uma amostra desta voz.'

export default function VoiceStudioPage() {
  const [voices, setVoices] = useState<CustomVoice[]>([])
  const [listError, setListError] = useState<string | null>(null)

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [previewText, setPreviewText] = useState('')
  const [formError, setFormError] = useState<string | null>(null)
  const [saveStatus, setSaveStatus] = useState<string | null>(null)

  const [previewTaskId, setPreviewTaskId] = useState<string | null>(null)
  const previewTask = usePollingTask<{ audioUrl: string }>(previewTaskId)

  const refresh = async () => {
    try {
      const { voices: list } = await listVoices()
      setVoices(list)
    } catch (e) {
      setListError(String(e))
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const preview = async () => {
    setFormError(null)
    if (!description.trim()) {
      setFormError('Descreva a voz antes de gerar uma prévia.')
      return
    }
    try {
      const { taskId } = await voiceSample(description, previewText)
      setPreviewTaskId(taskId)
    } catch (e) {
      setFormError(String(e))
    }
  }

  const save = async () => {
    setFormError(null)
    setSaveStatus(null)
    try {
      const { key, voices: list } = await saveVoice(name, description)
      setVoices(list)
      setSaveStatus(`Voz salva como [${key}] -- use essa tag no editor de transcrição.`)
      setName('')
      setDescription('')
    } catch (e) {
      setFormError(String(e))
    }
  }

  const remove = async (key: string) => {
    try {
      const { voices: list } = await deleteVoice(key)
      setVoices(list)
    } catch (e) {
      setListError(String(e))
    }
  }

  return (
    <div className="col" style={{ gap: 18 }}>
      <div className="panel">
        <div className="panel-header">
          <Sparkles size={14} />
          Criar voz
        </div>
        <div className="panel-body col">
          <span className="field-label">
            Crie uma voz descrevendo-a em português (ex: "um homem idoso, voz rouca e cansada,
            falando devagar"). Gere uma prévia, ajuste a descrição se necessário, e salve como
            preset -- ele passa a aparecer no editor de transcrição como uma tag <code>[chave]</code>.
          </span>
          <div className="col">
            <span className="field-label">Nome da voz</span>
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Ex: Vizinho Curioso" />
          </div>
          <div className="col">
            <span className="field-label">Descrição da voz</span>
            <textarea
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              rows={3}
              placeholder="Ex: um homem de meia-idade, voz grave e desconfiada, falando devagar"
            />
          </div>
          <div className="col">
            <span className="field-label">Texto da prévia (opcional)</span>
            <input
              value={previewText}
              onChange={(e) => setPreviewText(e.target.value)}
              placeholder={PREVIEW_TEXT_PLACEHOLDER}
            />
          </div>
          <div className="row wrap">
            <button onClick={preview}>
              <Play size={14} />
              Gerar prévia
            </button>
            <button className="primary" onClick={save} disabled={!name.trim() || !description.trim()}>
              <Save size={14} />
              Salvar como preset
            </button>
          </div>
          {formError && <div className="error-banner">{formError}</div>}
          <TaskProgress task={previewTask} />
          {previewTask?.status === 'done' && previewTask.result && (
            <audio controls src={previewTask.result.audioUrl} style={{ width: '100%' }} />
          )}
          {saveStatus && <div className="field-label">{saveStatus}</div>}
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <Layers size={14} />
          Presets salvos
        </div>
        <div className="panel-body col">
          {listError && <div className="error-banner">{listError}</div>}
          {voices.length === 0 && <div className="field-label">Nenhum preset ainda.</div>}
          {voices.map((v) => (
            <div key={v.key} className="voice-chip" style={{ alignItems: 'flex-start' }}>
              <div className="col" style={{ gap: 2, flex: 1, minWidth: 200 }}>
                <span style={{ fontWeight: 600 }}>
                  {v.name} <span className="field-label">[{v.key}]</span>
                </span>
                <span className="field-label">{v.description}</span>
              </div>
              <button className="ghost" onClick={() => remove(v.key)} style={{ padding: '4px 8px' }}>
                <Trash2 size={13} />
                Remover
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
