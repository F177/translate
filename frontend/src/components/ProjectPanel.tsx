import { FolderOpen, Save } from 'lucide-react'
import { useEffect, useState } from 'react'
import { listProjects, loadProject, saveProject } from '../api'

interface ProjectPanelProps {
  language: string
  taggedText: string
  originalText: string
  onLoad: (data: { language: string; taggedText: string; originalText: string }) => void
}

export default function ProjectPanel({ language, taggedText, originalText, onLoad }: ProjectPanelProps) {
  const [projects, setProjects] = useState<string[]>([])
  const [name, setName] = useState('')
  const [selected, setSelected] = useState('')
  const [status, setStatus] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = async () => {
    try {
      const { projects: list } = await listProjects()
      setProjects(list)
    } catch (e) {
      setError(String(e))
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const save = async () => {
    if (!name.trim()) {
      setError('Enter a project name first.')
      return
    }
    setError(null)
    try {
      const { projects: list } = await saveProject(name.trim(), language, taggedText, originalText)
      setProjects(list)
      setStatus(`Saved "${name.trim()}".`)
    } catch (e) {
      setError(String(e))
    }
  }

  const load = async () => {
    if (!selected) return
    setError(null)
    try {
      const data = await loadProject(selected)
      onLoad(data)
      setStatus(`Loaded "${selected}". Pick a target language to (re)translate.`)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="col">
      {error && <div className="error-banner">{error}</div>}
      <div className="row wrap">
        <input placeholder="Project name" value={name} onChange={(e) => setName(e.target.value)} style={{ flex: 1 }} />
        <button onClick={save}>
          <Save size={14} />
          Save
        </button>
      </div>
      <div className="row wrap">
        <select value={selected} onChange={(e) => setSelected(e.target.value)} style={{ flex: 1 }}>
          <option value="">Select a saved project...</option>
          {projects.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
        <button onClick={load} disabled={!selected}>
          <FolderOpen size={14} />
          Load
        </button>
      </div>
      {status && <div className="field-label">{status}</div>}
    </div>
  )
}
