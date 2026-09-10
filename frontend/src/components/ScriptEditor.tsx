import { Plus, Play, Trash2 } from 'lucide-react'
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import type { CustomVoice } from '../api'
import { listVoices } from '../api'
import { parseTaggedTranscript } from '../tags'
import InlineTaggedInput, { type InlineTaggedInputHandle } from './InlineTaggedInput'

export interface ScriptLine {
  start: number
  end: number
  text: string
}

export interface ScriptEditorHandle {
  /** Inserts "[tag] " into whichever row was last focused (falls back to the last row). */
  insertTag: (tag: string) => void
}

interface ScriptEditorProps {
  lines: ScriptLine[]
  onChange: (lines: ScriptLine[]) => void
  voicePresets: string[]
  onSeek: (seconds: number) => void
}

/** Splits a row's text into its leading [voice] tag (if any) and the rest, so the voice
 * dropdown can reflect what's already typed and rewrite just the tag part. */
function splitTag(text: string, voicePresets: string[]) {
  const segments = parseTaggedTranscript(text, voicePresets)
  if (segments.length === 0) return { voice: '', body: '' }
  return { voice: segments[0].voice, body: segments[0].text }
}

function withTag(body: string, voice: string): string {
  const prefix = voice ? `[${voice}] ` : ''
  return prefix + body
}

const ScriptEditor = forwardRef<ScriptEditorHandle, ScriptEditorProps>(function ScriptEditor(
  { lines, onChange, voicePresets, onSeek },
  ref,
) {
  const activeIndexRef = useRef<number | null>(null)
  const rowRefs = useRef<Map<number, InlineTaggedInputHandle>>(new Map())
  const [customVoices, setCustomVoices] = useState<CustomVoice[]>([])

  useEffect(() => {
    listVoices()
      .then(({ voices }) => setCustomVoices(voices))
      .catch(() => {
        /* Voice Studio presets just won't show up in the dropdown yet; typing a tag by hand still works. */
      })
  }, [])

  useImperativeHandle(ref, () => ({
    insertTag(tag: string) {
      const index = activeIndexRef.current ?? lines.length - 1
      if (index < 0) return
      rowRefs.current.get(index)?.insertTag(tag)
    },
  }))

  const updateLine = (index: number, patch: Partial<ScriptLine>) => {
    const next = lines.slice()
    next[index] = { ...next[index], ...patch }
    onChange(next)
  }

  const removeLine = (index: number) => {
    onChange(lines.filter((_, i) => i !== index))
  }

  const addLine = () => {
    const last = lines[lines.length - 1]
    onChange([...lines, { start: last?.end ?? 0, end: last?.end ?? 0, text: '' }])
    requestAnimationFrame(() => rowRefs.current.get(lines.length)?.focus())
  }

  const insertLineAfter = (index: number) => {
    const current = lines[index]
    const next = lines.slice()
    next.splice(index + 1, 0, { start: current?.end ?? 0, end: current?.end ?? 0, text: '' })
    onChange(next)
    requestAnimationFrame(() => rowRefs.current.get(index + 1)?.focus())
  }

  const knownVoiceKeys = new Set([...voicePresets, ...customVoices.map((v) => v.key)].map((v) => v.toLowerCase()))

  return (
    <div className="col" style={{ gap: 8 }}>
      {lines.length === 0 && (
        <div className="field-label">No transcript yet -- transcribe a video, or add a line manually below.</div>
      )}
      <div className="track-list" style={{ maxHeight: 460 }}>
        {lines.map((line, i) => {
          const { voice, body } = splitTag(line.text, voicePresets)
          const isCustomRaw = voice !== '' && !knownVoiceKeys.has(voice.toLowerCase())
          return (
            <div key={i} className="track-row">
              <button className="seek-btn ghost" onClick={() => onSeek(line.start)} title="Seek to this line">
                <Play size={12} />
              </button>
              <input
                className="timecode"
                type="number"
                step="0.01"
                value={line.start}
                onChange={(e) => updateLine(i, { start: Number(e.target.value) || 0 })}
                title="Start (seconds)"
              />
              <input
                className="timecode"
                type="number"
                step="0.01"
                value={line.end}
                onChange={(e) => updateLine(i, { end: Number(e.target.value) || 0 })}
                title="End (seconds)"
              />
              <select
                value={voice}
                onChange={(e) => updateLine(i, { text: withTag(body, e.target.value) })}
                title="Voice for this line"
                style={{ width: 116, flexShrink: 0 }}
              >
                <option value="">Narrator</option>
                {voicePresets.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
                {customVoices.map((v) => (
                  <option key={v.key} value={v.key}>
                    {v.name}
                  </option>
                ))}
                {isCustomRaw && <option value={voice}>{voice} (custom)</option>}
              </select>
              <InlineTaggedInput
                ref={(handle) => {
                  if (handle) rowRefs.current.set(i, handle)
                  else rowRefs.current.delete(i)
                }}
                value={line.text}
                onChange={(text) => updateLine(i, { text })}
                voicePresets={voicePresets}
                placeholder="Line text..."
                onFocus={() => {
                  activeIndexRef.current = i
                }}
                onEnter={() => {
                  if (i === lines.length - 1) addLine()
                  else rowRefs.current.get(i + 1)?.focus()
                }}
              />
              <button className="ghost" onClick={() => insertLineAfter(i)} title="Insert a new line after this one" style={{ padding: '4px 6px' }}>
                <Plus size={12} />
              </button>
              <button className="ghost" onClick={() => removeLine(i)} title="Remove this line" style={{ padding: '4px 6px' }}>
                <Trash2 size={12} />
              </button>
            </div>
          )
        })}
      </div>
      <button className="ghost" onClick={addLine} style={{ alignSelf: 'flex-start' }}>
        <Plus size={13} />
        Add line
      </button>
    </div>
  )
})

export default ScriptEditor
