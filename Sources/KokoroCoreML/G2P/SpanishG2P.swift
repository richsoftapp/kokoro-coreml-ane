import Foundation

/// 스페인어 텍스트 → Kokoro 음소열 + 낱말 토큰.
///
/// Kokoro의 스페인어 보이스(`ef_*`·`em_*`)는 misaki의 espeak-ng `es` 음소 표기로 학습됐다. 여기서는
/// espeak-ng을 싣지 않고(GPL-3.0) 같은 표기를 규칙으로 만든다 — 낱말 발음은 [[SpanishPhonemizer]],
/// 숫자는 [[SpanishNum2Word]]. 구두점은 Kokoro vocab에 있는 것만 남기고, 구두점 사이의 한 절을 단위로
/// 낱말 사이 동화를 적용한다(misaki가 구두점에서 끊어 espeak에 넘기는 것과 같다).
///
/// 반환하는 `[MToken]`은 [[EnglishG2P]]와 같은 계약이다 — `phonemes + whitespace`를 이어 붙이면 음소열이
/// 되고, 토큰별 음소 수가 duration과 1:1로 맞아 단어 타임스탬프가 그대로 나온다.
final class SpanishG2P: @unchecked Sendable {
    /// Kokoro 보이스 ID의 언어 접두사 `e`(ef_dora·em_alex·em_santa).
    static func handles(voice: String) -> Bool { voice.hasPrefix("e") }

    private enum Kind { case word, number, punctuation }

    private struct Piece {
        var kind: Kind
        var range: Range<String.Index>
        var text: String
        var whitespace = ""
        /// 낱말·숫자가 풀린 읽기 낱말들.
        var spoken: [String] = []
        var phonemes = ""
    }

    /// vocab에 있는 구두점. 값은 음소열에 넣을 문자.
    private static let punctuation: [Character: Character] = [
        ".": ".", ",": ",", ";": ";", ":": ":", "!": "!", "?": "?", "—": "—", "–": "—", "…": "…",
        "(": "(", ")": ")", "\"": "\"", "“": "“", "”": "”", "«": "“", "»": "”",
    ]
    /// 음소는 없지만 절을 끊는 문자.
    private static let silentBreaks: Set<Character> = ["¿", "¡", "[", "]", "{", "}", "/", "\n"]

    private static let abbreviations: [String: [String]] = [
        "sr": ["señor"], "sra": ["señora"], "srta": ["señorita"], "sres": ["señores"],
        "dr": ["doctor"], "dra": ["doctora"], "ud": ["usted"], "uds": ["ustedes"],
        "etc": ["etcétera"], "pág": ["página"], "núm": ["número"], "tel": ["teléfono"],
        "av": ["avenida"], "prof": ["profesor"],
    ]
    private static let units: [String: [String]] = [
        "km": ["kilómetros"], "kg": ["kilogramos"], "cm": ["centímetros"], "mm": ["milímetros"],
        "ml": ["mililitros"],
    ]
    private static let symbols: [Character: [String]] = [
        "%": ["por", "ciento"], "€": ["euros"], "$": ["dólares"], "£": ["libras"], "&": ["y"],
        "+": ["más"], "=": ["igual", "a"], "@": ["arroba"], "°": ["grados"],
    ]
    private static let letterNames: [Character: String] = [
        "a": "a", "b": "be", "c": "ce", "d": "de", "e": "e", "f": "efe", "g": "ge", "h": "hache",
        "i": "i", "j": "jota", "k": "ka", "l": "ele", "m": "eme", "n": "ene", "ñ": "eñe", "o": "o",
        "p": "pe", "q": "cu", "r": "erre", "s": "ese", "t": "te", "u": "u", "v": "uve",
        "w": "uve doble", "x": "equis", "y": "i griega", "z": "zeta",
    ]
    private static let spanishLetters = Set("abcdefghijklmnñopqrstuvwxyzáéíóúü")

    func phonemize(text: String) -> (String, [MToken]) {
        var pieces = tokenize(text)
        // 절 단위로 음소화한다.
        var start = 0
        while start < pieces.count {
            guard pieces[start].kind != .punctuation else { start += 1; continue }
            var end = start
            while end < pieces.count, pieces[end].kind != .punctuation, !(end > start && pieces[end - 1].whitespace == "\n") {
                end += 1
            }
            let words = pieces[start..<end].flatMap(\.spoken)
            let phones = SpanishPhonemizer.phonemize(words: words)
            var cursor = 0
            for index in start..<end {
                let count = pieces[index].spoken.count
                pieces[index].phonemes = phones[cursor..<cursor + count].filter { !$0.isEmpty }.joined(separator: " ")
                cursor += count
            }
            start = end
        }

        var tokens: [MToken] = []
        for piece in pieces where !piece.phonemes.isEmpty {
            tokens.append(MToken(
                text: piece.text, tokenRange: piece.range,
                whitespace: piece.whitespace.isEmpty ? "" : " ", phonemes: piece.phonemes
            ))
        }
        // 음소 없이 빠진 조각(¿·알 수 없는 기호)의 공백은 앞 토큰이 이어받는다 — 공백이 겹치지 않게.
        var carried = false
        var kept = 0
        for piece in pieces {
            if piece.phonemes.isEmpty {
                if !piece.whitespace.isEmpty { carried = true }
                continue
            }
            if carried, kept > 0, tokens[kept - 1].whitespace.isEmpty { tokens[kept - 1].whitespace = " " }
            carried = false
            kept += 1
        }
        if let last = tokens.last { last.whitespace = "" }
        let phonemes = tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined()
        return (phonemes, tokens)
    }

    // MARK: - 토큰화

    private func tokenize(_ text: String) -> [Piece] {
        var pieces: [Piece] = []
        var i = text.startIndex
        func isLetter(_ c: Character) -> Bool { c.isLetter }
        while i < text.endIndex {
            let c = text[i]
            if c.isWhitespace {
                if !pieces.isEmpty {
                    // 줄바꿈은 절 경계다.
                    if c.isNewline { pieces[pieces.count - 1].whitespace = "\n" }
                    else if pieces[pieces.count - 1].whitespace.isEmpty { pieces[pieces.count - 1].whitespace = " " }
                }
                i = text.index(after: i)
            } else if c.isNumber, c.wholeNumberValue != nil {
                var j = i
                while j < text.endIndex {
                    let d = text[j]
                    if d.wholeNumberValue != nil { j = text.index(after: j); continue }
                    // 자리 구분점·소수점은 양옆이 숫자일 때만 수의 일부다.
                    let next = text.index(after: j)
                    if d == "." || d == ",", next < text.endIndex, text[next].wholeNumberValue != nil { j = next; continue }
                    break
                }
                let raw = String(text[i..<j])
                pieces.append(Piece(kind: .number, range: i..<j, text: raw, spoken: Self.spokenNumber(raw)))
                i = j
            } else if isLetter(c) {
                var j = i
                while j < text.endIndex, isLetter(text[j]) || (text[j] == "'" || text[j] == "’") { j = text.index(after: j) }
                let raw = String(text[i..<j])
                var piece = Piece(kind: .word, range: i..<j, text: raw, spoken: Self.spokenWord(raw))
                // 약어 뒤 마침표는 문장 끝이 아니다(Sr. García).
                if j < text.endIndex, text[j] == ".", let expansion = Self.abbreviations[raw.lowercased()] {
                    j = text.index(after: j)
                    piece = Piece(kind: .word, range: i..<j, text: String(text[i..<j]), spoken: expansion)
                }
                pieces.append(piece)
                i = j
            } else {
                let next = text.index(after: i)
                if let mark = Self.punctuation[c] {
                    var piece = Piece(kind: .punctuation, range: i..<next, text: String(c))
                    piece.phonemes = String(mark)
                    pieces.append(piece)
                } else if Self.silentBreaks.contains(c) {
                    pieces.append(Piece(kind: .punctuation, range: i..<next, text: String(c)))
                } else if let spoken = Self.symbols[c] {
                    pieces.append(Piece(kind: .word, range: i..<next, text: String(c), spoken: spoken))
                }
                // 그 밖의 기호(하이픈·따옴표·이모지 등)는 낱말 구분자로만 쓰고 버린다.
                i = next
            }
        }
        return pieces
    }

    /// 낱말 하나를 읽기 낱말들로. 스페인어에 없는 글자는 바탕 글자로 접고, 모음 없는 낱말·대문자 약자는 글자 이름으로 읽는다.
    static func spokenWord(_ raw: String) -> [String] {
        let lower = raw.lowercased().filter { $0 != "'" && $0 != "’" }
        if let unit = units[lower] { return unit }
        var folded = ""
        for c in lower {
            if spanishLetters.contains(c) { folded.append(c); continue }
            if c == "ç" { folded.append("s"); continue }
            // à·ê·ö 같은 글자는 부호를 떼고 바탕 글자만 남긴다.
            if let base = String(c).decomposedStringWithCanonicalMapping.unicodeScalars.first,
               spanishLetters.contains(Character(base)) {
                folded.append(Character(base))
            }
        }
        guard !folded.isEmpty else { return [] }
        let hasVowel = folded.contains { "aeiouáéíóúüy".contains($0) }
        let isSingleConsonant = folded.count == 1 && !"aeouy".contains(folded)
        if !hasVowel || isSingleConsonant {
            return folded.flatMap { letterNames[$0]?.split(separator: " ").map(String.init) ?? [] }
        }
        return [folded]
    }

    /// "1.500" → mil quinientos, "3,14" → tres coma catorce. 점 뒤가 세 자리 묶음이 아니면 소수점으로 읽는다.
    static func spokenNumber(_ raw: String) -> [String] {
        var integer = raw
        var fraction: String?
        if let comma = raw.lastIndex(of: ","), raw.filter({ $0 == "," }).count == 1 {
            integer = String(raw[..<comma])
            fraction = String(raw[raw.index(after: comma)...])
        }
        let groups = integer.split(separator: ".").map(String.init)
        if fraction == nil, groups.count == 2, groups[1].count != 3 {
            integer = groups[0]
            fraction = groups[1]
        } else {
            integer = groups.joined()
        }
        integer = integer.filter { $0.wholeNumberValue != nil }
        var words = cardinal(integer)
        if let fraction, !fraction.isEmpty {
            let digits = fraction.filter { $0.wholeNumberValue != nil }
            words.append("coma")
            words += digits.hasPrefix("0") ? SpanishNum2Word.digits(digits) : cardinal(digits)
        }
        return words
    }

    private static func cardinal(_ digits: String) -> [String] {
        // 앞자리가 0인 수(우편번호·전화번호)와 범위를 넘는 수는 한 자리씩.
        if digits.count > 1, digits.hasPrefix("0") { return SpanishNum2Word.digits(digits) }
        guard digits.count <= 12, let value = Int(digits) else { return SpanishNum2Word.digits(digits) }
        return SpanishNum2Word.words(value)
    }
}
