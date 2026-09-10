// Run with: npx tsx src/tags.test.ts
// Mirrors the Python test suite (scratchpad/test_tag_parser.py) that validated
// backend/tagging.py's parse_tagged_transcript -- same cases, since these two must agree
// on tag syntax.

import { buildLyricsLines, colorForVoice, parseTaggedTranscript } from './tags'

const VOICE_PRESETS = ['voice1', 'voice2', 'voice3', 'voice4', 'voice5', 'voice6', 'voice7', 'voice8']

function assert(cond: boolean, msg: string): void {
  if (!cond) throw new Error('FAILED: ' + msg)
}

function deepEqual(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

console.log('1. Basic example')
{
  const segs = parseTaggedTranscript('[voice1] Here we go! [voice2] Got it!', VOICE_PRESETS)
  console.log(segs)
  assert(segs.length === 2, 'length')
  assert(deepEqual(segs[0], { text: 'Here we go!', voice: 'voice1' }), 'seg0')
  assert(deepEqual(segs[1], { text: 'Got it!', voice: 'voice2' }), 'seg1')
}
console.log('OK\n')

console.log('2. No tags -> single narrator segment')
{
  const segs = parseTaggedTranscript('just plain narration', VOICE_PRESETS)
  assert(deepEqual(segs, [{ text: 'just plain narration', voice: '' }]), 'segs')
}
console.log('OK\n')

console.log('3. Text before first tag uses narrator')
{
  const segs = parseTaggedTranscript('intro line [voice3] other person', VOICE_PRESETS)
  assert(deepEqual(segs[0], { text: 'intro line', voice: '' }), 'seg0')
  assert(deepEqual(segs[1], { text: 'other person', voice: 'voice3' }), 'seg1')
}
console.log('OK\n')

console.log('4. Narrator reset tag')
{
  const segs = parseTaggedTranscript('[voice1] a [narrator] b [voice1] c', VOICE_PRESETS)
  assert(deepEqual(segs[0], { text: 'a', voice: 'voice1' }), 'seg0')
  assert(deepEqual(segs[1], { text: 'b', voice: '' }), 'seg1 (narrator resets voice)')
  assert(deepEqual(segs[2], { text: 'c', voice: 'voice1' }), 'seg2')
}
console.log('OK\n')

console.log('5. Unknown tag treated as custom voice description')
{
  const segs = parseTaggedTranscript("[A tense old man's voice] custom voice line", VOICE_PRESETS)
  assert(deepEqual(segs, [{ text: 'custom voice line', voice: "A tense old man's voice" }]), 'segs')
}
console.log('OK\n')

console.log('6. Consecutive tags with no text between -> no empty segments')
{
  const segs = parseTaggedTranscript('[voice1][voice2] only one segment', VOICE_PRESETS)
  assert(segs.length === 1, 'length')
  assert(segs[0].voice === 'voice2', 'voice')
}
console.log('OK\n')

console.log('7. Empty string -> no segments')
{
  assert(parseTaggedTranscript('', VOICE_PRESETS).length === 0, 'empty')
}
console.log('OK\n')

console.log('8. Whitespace-only -> no segments')
{
  assert(parseTaggedTranscript('   \n\n  ', VOICE_PRESETS).length === 0, 'whitespace')
}
console.log('OK\n')

console.log('9. Unclosed bracket -> plain narrator text, no crash')
{
  const segs = parseTaggedTranscript('[voice1 this bracket never closes', VOICE_PRESETS)
  assert(segs.length === 1, 'length')
  assert(segs[0].voice === '', 'voice')
}
console.log('OK\n')

console.log('10. Case-insensitivity of tag keywords')
{
  const segs = parseTaggedTranscript('[VOICE1] upper', VOICE_PRESETS)
  assert(segs[0].voice === 'voice1', 'voice lowercased')
}
console.log('OK\n')

console.log('11. buildLyricsLines splits embedded newlines, keeping tag')
{
  const lines = buildLyricsLines('[voice1] line one\nline two\n[narrator] line three', VOICE_PRESETS)
  console.log(lines)
  assert(lines.length === 3, 'line count')
  assert(lines[0].voice === 'voice1' && lines[1].voice === 'voice1', 'first two share voice1')
  assert(lines[2].voice === '', 'third is narrator')
}
console.log('OK\n')

console.log('12. colorForVoice is stable and distinguishes voices')
{
  assert(colorForVoice('') === colorForVoice(''), 'narrator color stable')
  assert(colorForVoice('voice1') === colorForVoice('voice1'), 'voice1 color stable across calls')
  assert(colorForVoice('voice1') !== colorForVoice('voice2'), 'voice1 != voice2 (usually)')
}
console.log('OK\n')

console.log('ALL TS TAG PARSER TESTS PASSED')
