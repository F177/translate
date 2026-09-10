import { forwardRef, useImperativeHandle, useRef } from 'react'
import { tokenizeForHighlight } from '../tags'

export interface InlineTaggedInputHandle {
  insertTag: (tag: string) => void
  focus: () => void
}

interface InlineTaggedInputProps {
  value: string
  onChange: (value: string) => void
  voicePresets: string[]
  placeholder?: string
  onFocus?: () => void
  /** Enter moves to the next row in the script list, like a spreadsheet. */
  onEnter?: () => void
}

const SHARED_STYLE: React.CSSProperties = {
  margin: 0,
  padding: '0 8px',
  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
  fontSize: 13,
  lineHeight: '30px',
  height: 30,
  whiteSpace: 'pre',
  overflow: 'hidden',
  border: 'none',
  borderRadius: 6,
  boxSizing: 'border-box',
}

const InlineTaggedInput = forwardRef<InlineTaggedInputHandle, InlineTaggedInputProps>(
  function InlineTaggedInput({ value, onChange, voicePresets, placeholder, onFocus, onEnter }, ref) {
    const inputRef = useRef<HTMLInputElement | null>(null)
    const backdropRef = useRef<HTMLDivElement | null>(null)

    useImperativeHandle(ref, () => ({
      insertTag(tag: string) {
        const input = inputRef.current
        if (!input) return
        const start = input.selectionStart ?? value.length
        const end = input.selectionEnd ?? value.length
        const insertion = `[${tag}] `
        const next = value.slice(0, start) + insertion + value.slice(end)
        onChange(next)
        requestAnimationFrame(() => {
          input.focus()
          const caret = start + insertion.length
          input.setSelectionRange(caret, caret)
        })
      },
      focus() {
        inputRef.current?.focus()
      },
    }))

    const syncScroll = () => {
      if (inputRef.current && backdropRef.current) {
        backdropRef.current.scrollLeft = inputRef.current.scrollLeft
      }
    }

    const tokens = tokenizeForHighlight(value, voicePresets)

    return (
      <div style={{ position: 'relative', flex: 1, minWidth: 0, height: 30 }}>
        <div
          ref={backdropRef}
          aria-hidden
          style={{
            ...SHARED_STYLE,
            position: 'absolute',
            inset: 0,
            color: 'transparent',
            background: 'var(--bg-panel-2)',
            borderRadius: 6,
            pointerEvents: 'none',
          }}
        >
          {value.length === 0 ? (
            <span style={{ color: 'var(--text-faint)' }}>{placeholder}</span>
          ) : (
            tokens.map((tok, i) => (
              <span key={i} style={{ color: tok.color, fontWeight: tok.isTag ? 600 : 400 }}>
                {tok.text}
              </span>
            ))
          )}
        </div>
        <input
          ref={inputRef}
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onScroll={syncScroll}
          onFocus={onFocus}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault()
              onEnter?.()
            }
          }}
          placeholder={placeholder}
          spellCheck={false}
          style={{
            ...SHARED_STYLE,
            position: 'absolute',
            inset: 0,
            width: '100%',
            background: 'transparent',
            color: 'transparent',
            caretColor: 'var(--text)',
          }}
        />
      </div>
    )
  },
)

export default InlineTaggedInput
