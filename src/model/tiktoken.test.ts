import { describe, expect, it } from 'vitest'
import { bytePairEncode, kimiPieces, TiktokenEncoder } from './tiktoken'

describe('bytePairEncode', () => {
  it('merges the lowest-ranked pair first and stops when no pair has a rank', () => {
    expect(bytePairEncode('abc', new Map([['a', 0], ['b', 1], ['c', 2], ['ab', 3], ['bc', 10]]))).toEqual([3, 2])
  })

  it('keeps merging merged parts', () => {
    expect(bytePairEncode('abc', new Map([['a', 0], ['b', 1], ['c', 2], ['ab', 3], ['abc', 5]]))).toEqual([5])
  })

  it('throws on a byte missing from the ranks', () => {
    expect(() => bytePairEncode('az', new Map([['a', 0]]))).toThrow('byte 0x7a missing from tiktoken.model')
  })
})

describe('kimiPieces', () => {
  it('splits words, contractions, digit triples, newlines and Han runs', () => {
    const text = "Hello world's 12345\n\n你好"
    const pieces = kimiPieces(text)
    expect(pieces).toEqual(['Hello', " world's", ' ', '123', '45', '\n\n', '你好'])
    expect(pieces.join('')).toBe(text)
  })
})

describe('TiktokenEncoder', () => {
  const enc = new TiktokenEncoder(['SGVsbG8= 0', 'IHdvcmxk 1'].join('\n'), new Map([['<|open|>', 2]]))

  it('encodes pieces by their ranks and decodes ids back to text', () => {
    expect(enc.encode('Hello world')).toEqual([0, 1])
    expect(enc.piece(1)).toBe(' world')
  })

  it('looks up special tokens by name', () => {
    expect(enc.specialId('<|open|>')).toBe(2)
    expect(enc.piece(2)).toBe('<|open|>')
    expect(() => enc.specialId('<|nope|>')).toThrow('<|nope|> is not a Kimi special token')
  })
})
