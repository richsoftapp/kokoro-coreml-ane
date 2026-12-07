import Foundation

/// 스페인어(카스티야) 글자→음소 변환. Kokoro 스페인어 보이스(`e*`)가 학습한 음소 표기(misaki의
/// espeak-ng `es` 경로)를 규칙으로 재현한다. 입력은 구두점 없는 한 절(clause)의 낱말들이다 —
/// 낱말 사이 동화(un beso → um beso, 모음 뒤 b·d·g 약화)가 절 안에서만 일어나기 때문이다.
enum SpanishPhonemizer {
    struct Phone {
        var symbol: String
        var isNucleus = false
        /// 표기상 이중모음 안에서 갈라진 약모음(lu·e·go의 u) — 강세 위치를 셀 때는 음절로 치지 않는다.
        var splitsDiphthong = false
        /// 글자 g에서 온 x(gente). 앞 낱말의 n이 이 앞에서만 ŋ이 된다(con gentil → koŋ xentˈil).
        var fromG = false
        /// 0 없음 · 1 주강세 · 2 부강세
        var stress = 0
    }

    /// 강세 없이 읽는 기능어(관사·전치사·접속사·약세 대명사 등).
    static let unstressedWords: Set<String> = [
        "el", "la", "los", "las", "lo", "de", "del", "al", "a", "en", "con", "por", "sin",
        "que", "y", "o", "e", "u", "si", "se", "me", "te", "le", "les", "nos", "os",
        "su", "sus", "mi", "mis", "tu", "tus",
        "quien", "quienes", "tras", "bajo", "ante", "hacia",
        "para", "sobre", "pero", "porque", "como", "cuando", "donde", "desde", "entre",
        "aunque", "hasta", "adonde", "mientras", "cuanto", "cuanta", "cuantos", "cuantas",
        "nuestro", "nuestra", "nuestros", "nuestras", "vuestro", "vuestra", "vuestros", "vuestras",
    ]

    /// 절 하나의 낱말들을 낱말별 음소 문자열로 바꾼다.
    static func phonemize(words: [String]) -> [String] {
        var clause: [[Phone]] = words.enumerated().map { index, word in
            // 절 끝에 온 기능어는 강세를 받는다(¿de qué? → ðe kˈe, la casa de → ðˈe).
            phones(forWord: word.lowercased(), clauseFinal: index == words.count - 1)
        }
        applySandhi(&clause)
        return clause.map(render)
    }

    // MARK: - 낱말

    private static let accented: [Character: Character] = ["á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u"]
    private static func isVowelLetter(_ c: Character) -> Bool { "aeiouáéíóúü".contains(c) }

    private enum Seg {
        case consonant(String)
        /// letter: a e i o u, accent: 강세 부호, full: 약모음이라도 반모음이 되지 않음(ü)
        case vowel(Character, accent: Bool, full: Bool)
        /// 낱말 끝·자음 앞의 y — 앞 모음에 붙는 반모음
        case offglideY
        /// 모음 사이 h — 이중모음을 막는다(prohibir → pɾo·i·βiɾ)
        case hiatus
    }

    static func phones(forWord word: String, clauseFinal: Bool = false) -> [Phone] {
        // `+`로 이은 합성 수사(cuarenta+y+dos): 낱말마다 따로 읽어 붙이고 마지막 낱말만 주강세를 남긴다.
        if word.contains("+") {
            let parts = word.split(separator: "+").map(String.init)
            var joined: [Phone] = []
            for (index, part) in parts.enumerated() {
                var phones = part == "y" ? [Phone(symbol: "i", isNucleus: true)] : basePhones(forWord: part, suffixed: true)
                if index < parts.count - 1 {
                    for k in phones.indices where phones[k].stress == 1 { phones[k].stress = 2 }
                }
                joined += phones
            }
            return joined
        }
        // -mente 부사는 어간과 접미사가 각각 강세를 가진다(rápidamente → rˈapiðamˈente).
        if word.count > 7, word.hasSuffix("mente") {
            return basePhones(forWord: String(word.dropLast(5)), suffixed: true)
                + [Phone(symbol: "m"), Phone(symbol: "e", isNucleus: true, stress: 1),
                   Phone(symbol: "n"), Phone(symbol: "t"), Phone(symbol: "e", isNucleus: true)]
        }
        var phones = basePhones(forWord: word, suffixed: clauseFinal)
        // espeak-ng은 "ser"만 끝 r을 전동음으로 낸다 — 학습 표기를 따른다.
        if word == "ser" { phones[phones.count - 1].symbol = "r" }
        return phones
    }

    private static func basePhones(forWord word: String, suffixed: Bool) -> [Phone] {
        // México·mexicano의 x는 j 소리다(그 밖의 x는 ks).
        let isMexico = word.hasPrefix("méxic") || word.hasPrefix("mexic")
        let chars = Array(isMexico ? word.replacingOccurrences(of: "x", with: "j") : word)
        var segs: [Seg] = []
        var i = 0
        let n = chars.count
        func at(_ k: Int) -> Character? { k >= 0 && k < n ? chars[k] : nil }
        func isFront(_ c: Character?) -> Bool { c.map { "eiéí".contains($0) } ?? false }
        /// 앞 글자가 n·l·s거나 낱말 첫머리면 r은 전동음.
        while i < n {
            let c = chars[i]
            let next = at(i + 1)
            switch c {
            case "a", "e", "i", "o", "u":
                segs.append(.vowel(c, accent: false, full: false))
            case "á", "é", "í", "ó", "ú":
                segs.append(.vowel(accented[c]!, accent: true, full: false))
            case "ü":
                segs.append(.vowel("u", accent: false, full: true))
            case "b", "v": segs.append(.consonant("b"))
            case "c":
                if next == "h" { segs.append(.consonant("ʧ")); i += 1 }
                else if isFront(next) { segs.append(.consonant("θ")) }
                else { segs.append(.consonant("k")) }
            case "z": segs.append(.consonant("θ"))
            case "d": segs.append(.consonant("d"))
            case "f": segs.append(.consonant("f"))
            case "g":
                if isFront(next) { segs.append(.consonant("xg")) }
                else if next == "u", isFront(at(i + 2)) { segs.append(.consonant("g")); i += 1 }
                else { segs.append(.consonant("g")) }
            case "h":
                if let prev = at(i - 1), isVowelLetter(prev), let next, isVowelLetter(next) { segs.append(.hiatus) }
            case "j": segs.append(.consonant("x"))
            case "k": segs.append(.consonant("k"))
            case "l":
                if next == "l" { segs.append(.consonant("ʎ")); i += 1 } else { segs.append(.consonant("l")) }
            case "m": segs.append(.consonant("m"))
            case "n": segs.append(.consonant("n"))
            case "ñ": segs.append(.consonant("ɲ"))
            case "p": segs.append(.consonant("p"))
            case "q":
                segs.append(.consonant("k"))
                if next == "u" { i += 1 }
            case "r":
                let prev = at(i - 1)
                if next == "r" { segs.append(.consonant("r")); i += 1 }
                else if prev == nil || prev == "n" || prev == "l" || prev == "s" { segs.append(.consonant("r")) }
                else { segs.append(.consonant("ɾ")) }
            case "s":
                // 외래어의 sh(show·flash)만 ʃ. 낱말 안의 s+h(deshonra)는 s다.
                if next == "h", i == 0 || i == n - 2 { segs.append(.consonant("ʃ")); i += 1 } else { segs.append(.consonant("s")) }
            case "t": segs.append(.consonant("t"))
            case "w": segs.append(.consonant("w"))
            case "x":
                if i == 0 { segs.append(.consonant("s")) }
                else { segs.append(.consonant("k")); segs.append(.consonant("s")) }
            case "y":
                if n == 1 { segs.append(.vowel("i", accent: false, full: true)) }
                else if let next, isVowelLetter(next) { segs.append(.consonant("ʝ")) }
                else if let prev = at(i - 1), isVowelLetter(prev) { segs.append(.offglideY) }
                else { segs.append(.vowel("i", accent: false, full: true)) }
            default: break
            }
            i += 1
        }

        // 외래어의 겹자음(jazz·rock)은 하나로 읽는다. cc(acción → kθ)·nn(innovar)은 서로 다른 소리라 그대로다.
        var collapsed: [Seg] = []
        for seg in segs {
            if case .consonant(let s) = seg, case .consonant(let last)? = collapsed.last, s == last, s != "n" { continue }
            collapsed.append(seg)
        }
        segs = collapsed

        // 모음 연쇄 → 음절핵·반모음.
        var out: [Phone] = []
        var nucleusLetterAccent: [(index: Int, accent: Bool)] = []
        var k = 0
        func isWeak(_ s: Seg?) -> Bool {
            if case .vowel(let l, let accent, let full)? = s { return (l == "i" || l == "u") && !accent && !full }
            return false
        }
        func isVowelSeg(_ s: Seg?) -> Bool { if case .vowel? = s { return true }; return false }
        func seg(_ idx: Int) -> Seg? { idx >= 0 && idx < segs.count ? segs[idx] : nil }
        while k < segs.count {
            switch segs[k] {
            case .consonant(let s):
                if s == "xg" { out.append(Phone(symbol: "x", fromG: true)) } else { out.append(Phone(symbol: s)) }
            case .hiatus:
                break
            case .offglideY:
                // 앞 음절핵에 붙는다(아래에서 이중모음 기호로 합친다).
                if let last = out.indices.last, out[last].isNucleus {
                    out[last].symbol = falling(out[last].symbol, glide: "y")
                }
            case .vowel(let letter, let accent, let full):
                if full, letter == "u", isVowelSeg(seg(k + 1)) {
                    // ü + 모음: u를 따로 발음하되 강세 음절로는 세지 않는다(pingüino → piŋɡuˈino).
                    out.append(Phone(symbol: "u", isNucleus: true, splitsDiphthong: true))
                } else if isWeak(segs[k]), isVowelSeg(seg(k + 1)) {
                    // 상승 이중모음의 반모음(i·u + 모음)
                    let last = out.last, before = out.count >= 2 ? out[out.count - 2] : nil
                    let prev = last.flatMap { $0.isNucleus ? nil : $0.symbol }
                    let cluster = (prev == "l" || prev == "ɾ")
                        && before.map { !$0.isNucleus && "pbtdkgf".contains($0.symbol) } == true
                    let splits = cluster || prev == "r"
                        || (letter == "u" && (prev == "l" || prev == "ɾ"))
                        || (letter == "i" && prev == "l" && out.count == 1)
                    if splits {
                        out.append(Phone(symbol: String(letter), isNucleus: true, splitsDiphthong: true))
                    } else {
                        out.append(Phone(symbol: letter == "i" ? "j" : "w"))
                    }
                } else {
                    var symbol = String(letter)
                    // 하강 이중모음: 강모음 + 약모음(그 뒤가 모음이 아닐 때)
                    if let nxt = seg(k + 1), isWeak(nxt), !isVowelSeg(seg(k + 2)),
                       case .vowel(let g, _, _) = nxt, !(isWeak(segs[k])) {
                        // 강세 부호가 붙은 모음 뒤는 espeak이 합자 없이 두 글자로 낸다(habéis → aβˈeis).
                        symbol = accent ? symbol + String(g) : falling(symbol, glide: g)
                        k += 1
                    }
                    out.append(Phone(symbol: symbol, isNucleus: true))
                    nucleusLetterAccent.append((out.count - 1, accent))
                }
            }
            k += 1
        }

        // 강세.
        let allNuclei = out.indices.filter { out[$0].isNucleus }
        let nuclei = allNuclei.filter { !out[$0].splitsDiphthong }
        guard !nuclei.isEmpty else { return out }
        var primary: Int
        if let marked = nucleusLetterAccent.lastIndex(where: { $0.accent }) {
            primary = marked
        } else if nuclei.count == 1 {
            primary = 0
        } else if let last = chars.last, "aeiouns".contains(last) {
            primary = nuclei.count - 2
        } else {
            primary = nuclei.count - 1
        }
        // 주강세 e + n + 자음 → ɛ (gente → xˈɛnte). 강세 부호가 붙은 é와 -mente 접미사는 e 그대로.
        let p = nuclei[primary]
        let unstressed = (!suffixed || word == "y") && unstressedWords.contains(word)
        if !unstressed, out[p].symbol == "e", !nucleusLetterAccent[primary].accent,
           p + 2 < out.count, out[p + 1].symbol == "n",
           !out[p + 2].isNucleus, out[p + 2].symbol != "j", out[p + 2].symbol != "w" {
            out[p].symbol = "ɛ"
        }
        if unstressed {
            if nuclei.count > 1 { out[nuclei[primary]].stress = 2 }
        } else {
            out[nuclei[primary]].stress = 1
            // 부강세는 실제 발음 음절 기준으로 첫 음절부터 하나 걸러 붙는다.
            let phonetic = allNuclei.firstIndex(of: nuclei[primary])!
            var s = 0
            while s <= phonetic - 2 {
                if !out[allNuclei[s]].splitsDiphthong { out[allNuclei[s]].stress = 2 }
                s += 2
            }
        }
        return out
    }

    private static func falling(_ nucleus: String, glide: Character) -> String {
        switch (nucleus, glide) {
        case ("a", "i"), ("a", "y"): return "I"
        case ("a", "u"): return "W"
        case ("e", "i"), ("e", "y"): return "A"
        case ("e", "u"): return "eʊ"
        case ("o", "i"), ("o", "y"): return "oɪ"
        case ("o", "u"): return "ow"
        case ("u", "y"): return "uj"
        default: return nucleus + String(glide)
        }
    }

    // MARK: - 절 안 동화

    private static func applySandhi(_ clause: inout [[Phone]]) {
        // (낱말, 음소) 좌표를 한 줄로 편다.
        var coords: [(w: Int, p: Int)] = []
        for (w, word) in clause.enumerated() { for p in word.indices { coords.append((w, p)) } }
        func sym(_ i: Int) -> String? { i >= 0 && i < coords.count ? clause[coords[i].w][coords[i].p].symbol : nil }
        for i in coords.indices {
            let (w, p) = coords[i]
            let s = clause[w][p].symbol
            let prev = sym(i - 1), next = sym(i + 1)
            switch s {
            case "n":
                let wordFinal = p == clause[w].count - 1
                if next == "p" || next == "b" { clause[w][p].symbol = "m" }
                else if next == "g" || (next == "x" && (!wordFinal || clause[coords[i + 1].w][coords[i + 1].p].fromG)) {
                    clause[w][p].symbol = "ŋ"
                }
                else if wordFinal, next == "f", let after = sym(i + 2), after == "ɾ" || after == "l" {
                    clause[w][p].symbol = "m"
                } else if !wordFinal, next == "ʝ" {
                    clause[w][p].symbol = "ɲ"
                }
            case "b":
                if let prev, prev != "m", prev != "n" { clause[w][p].symbol = "β" }
            case "d":
                let wordFinal = p == clause[w].count - 1
                if wordFinal {
                    // 낱말 끝 d는 다음 낱말이 모음으로 시작할 때만 약화된다.
                    if w + 1 < clause.count, let f = clause[w + 1].first, f.isNucleus || f.symbol == "j" || f.symbol == "w" {
                        clause[w][p].symbol = "ð"
                    }
                } else if let prev, prev != "n", !(next == "w" && p == 0), next != "m", next != "l" {
                    clause[w][p].symbol = "ð"
                }
            case "p":
                if next == "t", p < clause[w].count - 1 { clause[w][p].symbol = "pː" }
            case "ʝ":
                if prev == "n" { clause[w][p].symbol = "ʤ" } else if prev == "ɲ" { clause[w][p].symbol = "" }
            case "g":
                if let prev, prev != "n", prev != "ŋ", next != "n", next != "m" { clause[w][p].symbol = "ɣ" } else { clause[w][p].symbol = "ɡ" }
            default: break
            }
        }
    }

    private static func render(_ phones: [Phone]) -> String {
        var s = ""
        for ph in phones {
            if ph.stress == 1 { s += "ˈ" } else if ph.stress == 2 { s += "ˌ" }
            s += ph.symbol
        }
        return s
    }
}
