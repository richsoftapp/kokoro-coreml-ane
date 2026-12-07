import Foundation

/// 스페인어 텍스트 → Kokoro 음소열 + 낱말 토큰.
///
/// Kokoro의 스페인어 보이스(`ef_*`·`em_*`)는 misaki의 espeak-ng `es` 음소 표기로 학습됐다. 여기서는
/// espeak-ng을 싣지 않고(GPL-3.0) 같은 표기를 규칙으로 만든다 — 낱말 발음은 [[SpanishPhonemizer]],
/// 숫자는 [[SpanishNum2Word]]. 구두점은 Kokoro vocab에 있는 것만 남기고, 구두점 사이의 한 절을 단위로
/// 낱말 사이 동화를 적용한다(misaki가 구두점에서 끊어 espeak에 넘기는 것과 같다).
///
/// 읽기 정규화([[normalize]])는 숫자·시각·날짜·통화·단위·서수·로마 숫자·약어·약자를 낱말로 푼다. 여러
/// 조각이 한 읽기로 묶이면(`12,50 €`·`8:30`·`3.º`) 토큰도 하나로 합쳐 원문 범위를 그대로 든다.
///
/// 반환하는 `[MToken]`은 [[EnglishG2P]]와 같은 계약이다 — `phonemes + whitespace`를 이어 붙이면 음소열이
/// 되고, 토큰별 음소 수가 duration과 1:1로 맞아 단어 타임스탬프가 그대로 나온다.
final class SpanishG2P: @unchecked Sendable {
    /// Kokoro 보이스 ID의 언어 접두사 `e`(ef_dora·em_alex·em_santa).
    static func handles(voice: String) -> Bool { voice.hasPrefix("e") }

    enum Kind { case word, number, symbol, punctuation }

    struct Piece {
        var kind: Kind
        var range: Range<String.Index>
        var text: String
        /// 뒤따르는 공백("" · " " · "\n")
        var whitespace = ""
        /// 읽기 낱말들. 구두점·읽지 않는 기호는 비어 있다.
        var spoken: [String] = []
        var phonemes = ""
        /// 정규화가 읽기를 확정했는지(기본 낱말 읽기를 덮어쓰지 않게).
        var resolved = false
    }

    /// vocab에 있는 구두점. 값은 음소열에 넣을 문자.
    private static let punctuation: [Character: Character] = [
        ".": ".", ",": ",", ";": ";", ":": ":", "!": "!", "?": "?", "—": "—", "–": "—", "…": "…",
        "(": "(", ")": ")", "\"": "\"", "“": "“", "”": "”", "«": "“", "»": "”",
    ]
    /// 음소는 없지만 절을 끊는 문자.
    private static let silentBreaks: Set<Character> = ["¿", "¡", "[", "]", "{", "}"]
    /// 규칙이 들여다보는 기호. 규칙에 안 걸리면 [[symbolWords]]로 읽거나 낱말 구분자로만 쓴다.
    private static let symbolCharacters: Set<Character> = [
        "%", "€", "$", "£", "&", "+", "=", "@", "°", "º", "ª", "/", "-", "_", "#", "*",
    ]
    private static let symbolWords: [Character: [String]] = [
        "%": ["por", "ciento"], "€": ["euros"], "$": ["dólares"], "£": ["libras"], "&": ["y"],
        "+": ["más"], "=": ["igual", "a"], "@": ["arroba"], "°": ["grados"],
    ]
    private static let currency: [Character: (one: String, many: String)] = [
        "€": ("euro", "euros"), "$": ("dólar", "dólares"), "£": ("libra", "libras"),
    ]

    /// 마침표가 붙는 약어. 마침표는 문장 끝이 아니므로 삼킨다.
    private static let abbreviations: [String: [String]] = [
        "sr": ["señor"], "sra": ["señora"], "srta": ["señorita"], "sres": ["señores"],
        "dr": ["doctor"], "dra": ["doctora"], "ud": ["usted"], "uds": ["ustedes"],
        "etc": ["etcétera"], "pág": ["página"], "págs": ["páginas"], "núm": ["número"], "tel": ["teléfono"],
        "av": ["avenida"], "avda": ["avenida"], "prof": ["profesor"], "art": ["artículo"],
        "aprox": ["aproximadamente"], "ej": ["ejemplo"], "dpto": ["departamento"], "cap": ["capítulo"],
        "ee": ["estados"], "uu": ["unidos"], "vol": ["volumen"],
    ]
    private static let units: [String: (one: String, many: String)] = [
        "km": ("kilómetro", "kilómetros"), "kg": ("kilogramo", "kilogramos"), "cm": ("centímetro", "centímetros"),
        "mm": ("milímetro", "milímetros"), "ml": ("mililitro", "mililitros"), "m": ("metro", "metros"),
        "g": ("gramo", "gramos"), "l": ("litro", "litros"), "h": ("hora", "horas"), "min": ("minuto", "minutos"),
        "s": ("segundo", "segundos"),
    ]
    private static let months = [
        "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre",
    ]
    private static let ordinals = [
        "", "primero", "segundo", "tercero", "cuarto", "quinto", "sexto", "séptimo", "octavo", "noveno", "décimo",
        "undécimo", "duodécimo", "decimotercero", "decimocuarto", "decimoquinto", "decimosexto", "decimoséptimo",
        "decimoctavo", "decimonoveno", "vigésimo",
    ]
    /// 로마 숫자를 기수로 읽게 하는 앞 낱말(siglo XVIII → dieciocho).
    private static let romanContexts: Set<String> = [
        "siglo", "siglos", "capítulo", "capítulos", "título", "tomo", "libro", "parte", "acto", "escena",
        "artículo", "sección", "volumen", "fase", "anexo", "apartado", "lección", "canto", "nivel",
    ]
    /// 로마 숫자처럼 생겼지만 낱말·약자인 대문자 토큰.
    private static let notRoman: Set<String> = ["MI", "DI", "CD", "MIL", "CIVIL", "MIX", "LI", "CC", "MD", "DC", "MM", "CI", "CV", "CM", "ML", "MC", "DL", "DM", "LC", "DIX", "LL"]
    /// 대문자로 써도 낱말로 읽는 두 글자(제목·강조).
    private static let twoLetterWords: Set<String> = [
        "el", "la", "de", "un", "en", "lo", "le", "se", "me", "te", "su", "mi", "tu", "ya", "yo", "no",
        "si", "sí", "ni", "al", "ha", "he", "es", "va", "da", "ve", "ir", "os", "tú", "él", "fe", "oh", "ah",
    ]
    /// 스페인어 철자 규칙으로 읽으면 어긋나는 흔한 외래어의 발음 표기.
    private static let respellings: [String: String] = [
        "google": "gúguel", "software": "sóftuer", "hardware": "járduer", "jazz": "yas", "rock": "rok",
        "iphone": "áifon", "ipad": "áipad", "youtube": "yutub", "facebook": "féisbuk", "whatsapp": "guasap",
        "email": "iméil", "online": "onláin", "microsoft": "máicrosoft", "apple": "ápel", "twitter": "tuíter",
        "bluetooth": "blútuz", "smartphone": "esmárfon", "marketing": "márquetin", "show": "chou",
        "hobby": "jobi", "whisky": "güiski", "sandwich": "sángüich", "shopping": "chopin", "and": "an",
        "roll": "rol", "pizza": "pitsa", "wifi": "guaifái", "streaming": "estrímin", "podcast": "pódcast",
    ]
    private static let letterNames: [Character: String] = [
        // 기능어(a·de·e·o·u·te)와 겹치는 이름은 강세 부호를 붙여 강세 없이 읽히지 않게 한다.
        "a": "á", "b": "be", "c": "ce", "d": "dé", "e": "é", "f": "efe", "g": "ge", "h": "hache",
        "i": "í", "j": "jota", "k": "ka", "l": "ele", "m": "eme", "n": "ene", "ñ": "eñe", "o": "ó",
        "p": "pe", "q": "cu", "r": "erre", "s": "ese", "t": "té", "u": "ú", "v": "uve",
        "w": "uve doble", "x": "equis", "y": "i griega", "z": "zeta",
    ]
    private static let spanishLetters = Set("abcdefghijklmnñopqrstuvwxyzáéíóúü")

    func phonemize(text: String) -> (String, [MToken]) {
        var pieces = Self.normalize(Self.tokenize(text), in: text)
        // 절 단위로 음소화한다. 절은 구두점·줄바꿈에서 끊긴다.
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

        // 토큰 사이 공백: 원문에 공백이 있거나, 읽지 않는 조각(하이픈·¿)이 끼었거나, 낱말끼리 붙어 있을 때("75%").
        var tokens: [MToken] = []
        var lastKind: Kind?
        var silentBetween = false
        for piece in pieces {
            guard !piece.phonemes.isEmpty else {
                if !tokens.isEmpty { silentBetween = true }
                if !piece.whitespace.isEmpty, let last = tokens.last, last.whitespace.isEmpty { last.whitespace = " " }
                continue
            }
            if let last = tokens.last, last.whitespace.isEmpty {
                let bothSpoken = lastKind != .punctuation && piece.kind != .punctuation
                if bothSpoken || (silentBetween && lastKind != .punctuation) { last.whitespace = " " }
            }
            tokens.append(MToken(
                text: piece.text, tokenRange: piece.range,
                whitespace: piece.whitespace.isEmpty ? "" : " ", phonemes: piece.phonemes
            ))
            lastKind = piece.kind
            silentBetween = false
        }
        if let last = tokens.last { last.whitespace = "" }
        let phonemes = tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined()
        return (phonemes, tokens)
    }

    // MARK: - 토큰화

    static func tokenize(_ text: String) -> [Piece] {
        var pieces: [Piece] = []
        var i = text.startIndex
        while i < text.endIndex {
            let c = text[i]
            if c.isWhitespace {
                if !pieces.isEmpty {
                    // 줄바꿈은 절 경계다.
                    if c.isNewline { pieces[pieces.count - 1].whitespace = "\n" }
                    else if pieces[pieces.count - 1].whitespace.isEmpty { pieces[pieces.count - 1].whitespace = " " }
                }
                i = text.index(after: i)
            } else if c.wholeNumberValue != nil, c.isASCII {
                var j = i
                while j < text.endIndex {
                    let d = text[j]
                    if d.wholeNumberValue != nil, d.isASCII { j = text.index(after: j); continue }
                    // 자리 구분점·소수점은 양옆이 숫자일 때만 수의 일부다.
                    let next = text.index(after: j)
                    if d == "." || d == ",", next < text.endIndex, text[next].wholeNumberValue != nil, text[next].isASCII {
                        j = next
                        continue
                    }
                    break
                }
                let raw = String(text[i..<j])
                pieces.append(Piece(kind: .number, range: i..<j, text: raw, spoken: spokenNumber(raw)))
                i = j
            } else if c.isLetter, c != "º", c != "ª" {
                var j = i
                while j < text.endIndex, (text[j].isLetter && text[j] != "º" && text[j] != "ª") || text[j] == "'" || text[j] == "’" {
                    j = text.index(after: j)
                }
                let raw = String(text[i..<j])
                var piece = Piece(kind: .word, range: i..<j, text: raw, spoken: spokenWord(raw))
                // 약어 뒤 마침표는 문장 끝이 아니다(Sr. García). 단, 문장 끝의 "etc."는 마침표를 남긴다.
                if j < text.endIndex, text[j] == ".", let expansion = abbreviations[raw.lowercased()] {
                    let afterDot = text.index(after: j)
                    // 글·줄의 끝이면 어떤 약어든 그 마침표가 문장 끝이기도 하다(…en EE. UU.).
                    let atEnd = afterDot == text.endIndex || text[afterDot].isNewline
                    let endsSentence = atEnd || (raw.lowercased() == "etc" && isSentenceEnd(text, from: afterDot))
                    if !endsSentence {
                        j = afterDot
                        piece = Piece(kind: .word, range: i..<j, text: String(text[i..<j]), spoken: expansion, resolved: true)
                    } else {
                        piece.spoken = expansion
                        piece.resolved = true
                    }
                }
                pieces.append(piece)
                i = j
            } else {
                let next = text.index(after: i)
                if let mark = punctuation[c] {
                    var piece = Piece(kind: .punctuation, range: i..<next, text: String(c))
                    piece.phonemes = String(mark)
                    pieces.append(piece)
                } else if silentBreaks.contains(c) {
                    pieces.append(Piece(kind: .punctuation, range: i..<next, text: String(c)))
                } else if symbolCharacters.contains(c) {
                    pieces.append(Piece(kind: .symbol, range: i..<next, text: String(c)))
                } else if !pieces.isEmpty, pieces[pieces.count - 1].whitespace.isEmpty, pieces[pieces.count - 1].kind != .punctuation {
                    // 그 밖의 기호(이모지 등)는 버리되 낱말은 갈라 둔다.
                    pieces.append(Piece(kind: .symbol, range: i..<next, text: String(c)))
                }
                i = next
            }
        }
        return pieces
    }

    private static func isSentenceEnd(_ text: String, from index: String.Index) -> Bool {
        var k = index
        while k < text.endIndex, text[k] == " " { k = text.index(after: k) }
        guard k < text.endIndex else { return true }
        return text[k].isNewline || text[k].isUppercase || text[k] == "¿" || text[k] == "¡"
    }

    // MARK: - 읽기 정규화

    /// 여러 조각에 걸친 읽기를 푼다. 묶인 조각은 하나로 합쳐 원문 범위를 유지한다.
    static func normalize(_ input: [Piece], in text: String) -> [Piece] {
        var pieces = input
        /// `range`의 조각들을 첫 조각으로 합치고 읽기를 정한다.
        func merge(_ range: ClosedRange<Int>, spoken: [String]) {
            let lower = pieces[range.lowerBound].range.lowerBound
            let upper = pieces[range.upperBound].range.upperBound
            var merged = Piece(kind: .word, range: lower..<upper, text: String(text[lower..<upper]), spoken: spoken, resolved: true)
            merged.whitespace = pieces[range.upperBound].whitespace
            pieces.replaceSubrange(range, with: [merged])
        }
        func adjacent(_ i: Int) -> Bool { i >= 0 && i + 1 < pieces.count && pieces[i].whitespace.isEmpty }
        func isNumber(_ i: Int) -> Bool { i >= 0 && i < pieces.count && pieces[i].kind == .number && !pieces[i].resolved }
        func isText(_ i: Int, _ value: String) -> Bool { i >= 0 && i < pieces.count && pieces[i].text == value }
        func plainInteger(_ i: Int) -> Int? {
            isNumber(i) && pieces[i].text.allSatisfy(\.isNumber) ? Int(pieces[i].text) : nil
        }

        var i = 0
        while i < pieces.count {
            defer { i += 1 }
            let piece = pieces[i]
            switch piece.kind {
            case .number where !piece.resolved:
                // 날짜 22/12/2025
                if let day = plainInteger(i), adjacent(i), isText(i + 1, "/"), adjacent(i + 1),
                   let month = plainInteger(i + 2), adjacent(i + 2), isText(i + 3, "/"), adjacent(i + 3),
                   let year = plainInteger(i + 4), (1...31).contains(day), (1...12).contains(month) {
                    let dayWords = day == 1 ? ["uno"] : SpanishNum2Word.words(day)
                    merge(i...i + 4, spoken: dayWords + ["de", months[month - 1], "de"] + SpanishNum2Word.words(year))
                    continue
                }
                // 시각 8:30
                if let hour = plainInteger(i), adjacent(i), isText(i + 1, ":"), adjacent(i + 1),
                   let minute = plainInteger(i + 2), pieces[i + 2].text.count == 2, hour < 25, minute < 60 {
                    var words = SpanishNum2Word.words(hour)
                    if minute > 0 { words += minute < 10 ? ["cero"] + SpanishNum2Word.words(minute) : SpanishNum2Word.words(minute) }
                    merge(i...i + 2, spoken: words)
                    continue
                }
                // 서수 3.º · 2ª
                var mark = i + 1
                if adjacent(i), isText(mark, "."), adjacent(mark) { mark += 1 }
                if adjacent(mark - 1), isText(mark, "º") || isText(mark, "ª"), let value = plainInteger(i) {
                    var words = SpanishNum2Word.words(value)
                    if (1...20).contains(value) {
                        var ordinal = ordinals[value]
                        if pieces[mark].text == "ª" {
                            ordinal = String(ordinal.dropLast()) + "a"
                        } else if value == 1 || value == 3, mark + 1 < pieces.count, pieces[mark + 1].kind == .word,
                                  pieces[mark + 1].text.count > 1 {
                            // 남성 명사 앞에서는 primer·tercer(3.º piso → tercer piso).
                            ordinal = String(ordinal.dropLast())
                        }
                        words = [ordinal]
                    }
                    merge(i...mark, spoken: words)
                    continue
                }
                // 단위 42 km · 통화 12,50 € · 퍼센트
                let isOne = piece.text == "1"
                if i + 1 < pieces.count {
                    let next = pieces[i + 1]
                    if next.kind == .word, !next.resolved, let unit = units[next.text.lowercased()] ?? (next.text == "L" ? units["l"] : nil),
                       next.text == next.text.lowercased() || next.text == "L" {
                        var words = isOne ? ["un"] : piece.spoken
                        var last = i + 1
                        // km/h
                        if adjacent(i + 1), isText(i + 2, "/"), adjacent(i + 2), i + 3 < pieces.count,
                           let per = units[pieces[i + 3].text.lowercased()] {
                            words += [isOne ? unit.one : unit.many, "por", per.one]
                            last = i + 3
                        } else {
                            words.append(isOne ? unit.one : unit.many)
                        }
                        merge(i...last, spoken: words)
                        continue
                    }
                    if next.kind == .symbol, let symbol = next.text.first, let name = currency[symbol] {
                        merge(i...i + 1, spoken: (isOne ? ["un"] : piece.spoken) + [isOne ? name.one : name.many])
                        continue
                    }
                }
            case .symbol:
                guard let symbol = piece.text.first else { continue }
                // $99 → noventa y nueve dólares
                if let name = currency[symbol], adjacent(i), isNumber(i + 1) {
                    let isOne = pieces[i + 1].text == "1"
                    merge(i...i + 1, spoken: (isOne ? ["un"] : pieces[i + 1].spoken) + [isOne ? name.one : name.many])
                    i -= 1   // 합친 조각은 이미 확정이라 다시 봐도 그대로다.
                    continue
                }
                // -5 → menos cinco (앞이 비었거나 공백·구두점일 때만; 3-1·2025-2026은 범위·점수다)
                if symbol == "-", adjacent(i), isNumber(i + 1),
                   i == 0 || !pieces[i - 1].whitespace.isEmpty || pieces[i - 1].kind == .punctuation {
                    pieces[i].spoken = ["menos"]
                    pieces[i].resolved = true
                    continue
                }
                // °C
                if symbol == "°", adjacent(i), i + 1 < pieces.count, ["C", "F"].contains(pieces[i + 1].text) {
                    merge(i...i + 1, spoken: ["grados", pieces[i + 1].text == "C" ? "celsius" : "fárenjait"])
                    continue
                }
                // 10 / 2 → diez entre dos
                if symbol == "/", i > 0, isNumber(i - 1) || pieces[i - 1].kind == .number, isNumber(i + 1),
                   !pieces[i - 1].whitespace.isEmpty, !piece.whitespace.isEmpty {
                    pieces[i].spoken = ["entre"]
                    pieces[i].resolved = true
                    continue
                }
                if let words = symbolWords[symbol] {
                    pieces[i].spoken = words
                    pieces[i].resolved = true
                }
            case .punctuation where piece.text == ".":
                // 붙여 쓴 점(ejemplo.com) → punto
                if i > 0, pieces[i - 1].whitespace.isEmpty, piece.whitespace.isEmpty, i + 1 < pieces.count,
                   pieces[i - 1].kind == .word, pieces[i + 1].kind == .word {
                    pieces[i].kind = .word
                    pieces[i].phonemes = ""
                    pieces[i].spoken = ["punto"]
                    pieces[i].resolved = true
                }
            case .word where !piece.resolved:
                let lower = piece.text.lowercased()
                // n.º · nº → número
                if lower == "n" {
                    var mark = i + 1
                    if adjacent(i), isText(mark, "."), adjacent(mark) { mark += 1 }
                    if adjacent(mark - 1), isText(mark, "º") {
                        merge(i...mark, spoken: ["número"])
                        continue
                    }
                }
                // C/ Mayor → calle
                if lower == "c", adjacent(i), isText(i + 1, "/"), !pieces[i + 1].whitespace.isEmpty {
                    merge(i...i + 1, spoken: ["calle"])
                    continue
                }
                if let value = romanValue(piece.text) {
                    let previous = i > 0 && pieces[i - 1].kind == .word ? pieces[i - 1].text : nil
                    let previousLower = previous?.lowercased() ?? ""
                    let afterContext = romanContexts.contains(previousLower)
                    let afterName = previous?.first?.isUppercase == true && !afterContext && i > 1
                        || (previous?.first?.isUppercase == true && !afterContext && previous!.count > 2)
                    // 한 글자(I·V·X)는 앞 낱말이 받쳐 줄 때만 로마 숫자로 본다.
                    guard piece.text.count > 1 || afterContext || afterName else { continue }
                    var words = SpanishNum2Word.words(value)
                    if afterName, (1...10).contains(value) {
                        // 군주·교황 이름 뒤는 서수(Felipe VI → sexto, Isabel II → segunda).
                        var ordinal = ordinals[value]
                        if previousLower.hasSuffix("a") || previousLower == "isabel" { ordinal = String(ordinal.dropLast()) + "a" }
                        words = [ordinal]
                    }
                    pieces[i].spoken = words
                    pieces[i].resolved = true
                }
            default:
                break
            }
        }
        return pieces
    }

    /// 대문자 로마 숫자(2글자 이상이거나 문맥이 받쳐 주는 I·V·X)의 값. 낱말·약자와 겹치는 꼴은 제외한다.
    static func romanValue(_ raw: String) -> Int? {
        guard !raw.isEmpty, raw.count <= 8, raw.allSatisfy({ "IVXLCDM".contains($0) }), !notRoman.contains(raw) else { return nil }
        if raw.count == 1, !"IVX".contains(raw) { return nil }
        let values: [Character: Int] = ["I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000]
        var total = 0
        let chars = Array(raw)
        for (index, c) in chars.enumerated() {
            let value = values[c]!
            if index + 1 < chars.count, values[chars[index + 1]]! > value { total -= value } else { total += value }
        }
        // 표준 표기로 되돌려 같을 때만 인정한다(IIII·VX 같은 꼴을 거른다).
        guard total > 0, total < 4000, roman(total) == raw else { return nil }
        return total
    }

    private static func roman(_ value: Int) -> String {
        let table: [(Int, String)] = [
            (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
        ]
        var rest = value, out = ""
        for (n, s) in table { while rest >= n { out += s; rest -= n } }
        return out
    }

    /// 낱말 하나를 읽기 낱말들로. 스페인어에 없는 글자는 바탕 글자로 접고, 낱말로 읽을 수 없는 약자는 글자 이름으로 읽는다.
    static func spokenWord(_ raw: String) -> [String] {
        let lower = raw.lowercased().filter { $0 != "'" && $0 != "’" }
        if let respelled = respellings[lower] { return [respelled] }
        if lower.count > 1, let unit = units[lower], lower.count > 2 || lower == "km" || lower == "kg" || lower == "cm" || lower == "mm" || lower == "ml" {
            return [unit.many]
        }
        if lower == "eeuu" { return ["estados", "unidos"] }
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
        if shouldSpell(folded, isUppercase: raw.count > 1 && raw == raw.uppercased()) {
            return folded.flatMap { letterNames[$0]?.split(separator: " ").map(String.init) ?? [] }
        }
        return [folded]
    }

    /// 글자 이름으로 읽을지. 모음이 없거나, 대문자 약자인데 스페인어 음절로 읽히지 않는 꼴(ADN·DNI·UE)이면 철자로 읽는다.
    private static func shouldSpell(_ word: String, isUppercase: Bool) -> Bool {
        let vowels = Set("aeiouáéíóúü")
        let chars = Array(word)
        if chars.count == 1 { return !"aeouy".contains(chars[0]) }
        guard chars.contains(where: { vowels.contains($0) || $0 == "y" }) else { return true }
        guard isUppercase, chars.count <= 5 else { return false }
        if chars.count == 2 { return !twoLetterWords.contains(word) }
        // 모음만 이어지거나(UE·EEUU), 첫머리·끝의 자음 묶음이 스페인어에 없으면 철자로.
        if chars.allSatisfy({ vowels.contains($0) }) { return true }
        let head = String(chars.prefix { !vowels.contains($0) })
        let tail = String(chars.reversed().prefix { !vowels.contains($0) }.reversed())
        let legalHeads: Set<String> = ["", "pl", "pr", "bl", "br", "tr", "dr", "cl", "cr", "gl", "gr", "fl", "fr", "ch", "ll", "qu"]
        if head.count > 1, !legalHeads.contains(head) { return true }
        if tail.count > 1 { return true }
        return false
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
        } else if groups.count > 1, !groups.dropFirst().allSatisfy({ $0.count == 3 }) {
            // 1.2.3.4 같은 판 번호·IP는 묶음마다 따로 읽는다.
            return groups.flatMap { cardinal($0) }
        } else {
            integer = groups.joined()
        }
        integer = integer.filter { $0.wholeNumberValue != nil }
        var words = cardinal(integer)
        if let fraction, !fraction.isEmpty {
            let digits = fraction.filter { $0.wholeNumberValue != nil }
            words.append("coma")
            // 소수부가 길거나 0으로 시작하면 한 자리씩 읽는다(3,14159 → uno cuatro uno cinco nueve).
            words += digits.hasPrefix("0") || digits.count > 3 ? SpanishNum2Word.digits(digits) : cardinal(digits)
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
