// TypeScript port of backend/tagging.py's parse_tagged_transcript, used ONLY for instant
// client-side preview/coloring/karaoke-sync. The Python version in backend/tagging.py is
// authoritative for what actually gets synthesized -- this only needs to agree with it on
// tag syntax, not share code. Keep the two in sync by hand if the syntax ever changes.

export interface Segment {
  text: string
  voice: string
}

export interface LyricsLine {
  text: string
  voice: string
}

const TAG_RE = /\[([^[\]]+)]/g

/**
 * Parse an inline-tagged transcript into segments. A [tag] sets the voice for all text
 * after it, until the next tag; text before the first tag uses the default narrator voice.
 *
 * Recognized tag keywords (case-insensitive):
 *   - a key in voicePresets : a preset voice
 *   - narrator / none       : reset to the default narrator voice
 *   - anything else         : treated as a raw custom voice-design description
 */
export function parseTaggedTranscript(text: string, voicePresets: string[]): Segment[] {
  const voiceSet = new Set(voicePresets.map((v) => v.toLowerCase()))
  const segments: Segment[] = []
  let currentVoice = ''
  let pos = 0

  TAG_RE.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = TAG_RE.exec(text)) !== null) {
    const chunk = text.slice(pos, match.index).trim()
    if (chunk) {
      segments.push({ text: chunk, voice: currentVoice })
    }
    const part = match[1].trim()
    const key = part.toLowerCase()
    if (key === 'narrator' || key === 'none' || key === '') {
      currentVoice = ''
    } else if (voiceSet.has(key)) {
      currentVoice = key
    } else {
      currentVoice = part
    }
    pos = match.index + match[0].length
  }

  const tail = text.slice(pos).trim()
  if (tail) {
    segments.push({ text: tail, voice: currentVoice })
  }
  return segments
}

/** Splits each parsed segment on embedded newlines too, so each visual line (one per
 * original transcribed row, in the common case) can be matched positionally against
 * timestamps for the Lyrics View / karaoke sync. */
export function buildLyricsLines(text: string, voicePresets: string[]): LyricsLine[] {
  const lines: LyricsLine[] = []
  for (const seg of parseTaggedTranscript(text, voicePresets)) {
    for (const line of seg.text.split('\n')) {
      const trimmed = line.trim()
      if (trimmed) {
        lines.push({ text: trimmed, voice: seg.voice })
      }
    }
  }
  return lines
}

// Same palette as the retired Gradio UI's _VOICE_COLORS, for visual continuity.
const VOICE_COLORS = [
  '#e5e5e5', '#4fc3f7', '#81c784', '#ffb74d',
  '#e57373', '#ba68c8', '#4dd0e1', '#ff8a65', '#4db6ac',
]

/** Deterministic (not JS's Map/object iteration order, and not Math.random) hash so a
 * voice's color is stable across reloads -- a small FNV-1a variant, plain JS has no
 * built-in stable string hash. */
function stableHash(value: string): number {
  let hash = 0x811c9dc5
  for (let i = 0; i < value.length; i++) {
    hash ^= value.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return hash >>> 0
}

export function colorForVoice(voice: string): string {
  if (!voice) return VOICE_COLORS[0]
  return VOICE_COLORS[1 + (stableHash(voice) % (VOICE_COLORS.length - 1))]
}

export interface HighlightToken {
  text: string
  isTag: boolean
  color: string
}

/**
 * Tokenizes raw editor text for a live-highlight overlay. Unlike parseTaggedTranscript,
 * this preserves every character verbatim (including whitespace/newlines) so the token
 * text can be concatenated back into the exact original string -- required for the
 * highlight backdrop to line up character-for-character behind the real textarea.
 */
export function tokenizeForHighlight(text: string, voicePresets: string[]): HighlightToken[] {
  const voiceSet = new Set(voicePresets.map((v) => v.toLowerCase()))
  const tokens: HighlightToken[] = []
  let currentVoice = ''
  let pos = 0

  TAG_RE.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = TAG_RE.exec(text)) !== null) {
    if (match.index > pos) {
      tokens.push({ text: text.slice(pos, match.index), isTag: false, color: colorForVoice(currentVoice) })
    }
    const part = match[1].trim()
    const key = part.toLowerCase()
    if (key === 'narrator' || key === 'none' || key === '') {
      currentVoice = ''
    } else if (voiceSet.has(key)) {
      currentVoice = key
    } else {
      currentVoice = part
    }
    tokens.push({ text: match[0], isTag: true, color: '#666a75' })
    pos = match.index + match[0].length
  }

  if (pos < text.length) {
    tokens.push({ text: text.slice(pos), isTag: false, color: colorForVoice(currentVoice) })
  }
  return tokens
}
