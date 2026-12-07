import Foundation
import Testing

@testable import KokoroCoreML

/// 스페인어 G2P. 기대값은 Kokoro 스페인어 보이스의 학습 표기 — espeak-ng 1.52 `es` IPA에 misaki의
/// 이중모음 치환(aɪ→I·aʊ→W·eɪ→A·tʃ→ʧ)을 적용한 것 — 을 그대로 옮긴 것이다.
@Suite("SpanishG2P")
struct SpanishG2PTests {
    private func clause(_ text: String) -> String {
        SpanishPhonemizer.phonemize(words: text.split(separator: " ").map(String.init)).joined(separator: " ")
    }

    @Test("절 단위 발음이 espeak-ng 표기와 같다")
    func clauses() {
        let cases: [(String, String)] = [
            ("que pese tanto que no le pueda llevar", "ke pˈese tˈanto ke nˈo le pwˈeða ʎeβˈaɾ"),
            ("mira todas sus acciones y movimientos", "mˈiɾa tˈoðas sus akθjˈones i mˌoβimjˈɛntos"),
            ("es argumento que nada ignora", "ˈes ˌaɾɣumˈɛnto ke nˈaða iɡnˈoɾa"),
            ("cómo habéis alabado este vino llamándole hideputa", "kˈomo aβˈeis ˌalaβˈaðo ˈeste βˈino ʎamˈandole ˌiðepˈuta"),
            ("y subímonos un grandísimo trecho en la montaña", "i suβˈimonos ˈuŋ ɡɾandˈisimo tɾˈeʧo en la montˈaɲa"),
            ("el miedo y ruido", "el mjˈeðo i ruˈiðo"),
            ("porque hace al caso a nuestro cuento", "pˌoɾke ˈaθe al kˈaso a nwˌestɾo kwˈɛnto"),
            ("sin pendencias ni penas", "sim pendˈɛnθjas nˈi pˈenas"),
            ("y por el que él tenía de leerla", "i poɾ el ke ˈel tenˈia ðe leˈeɾla"),
            ("que es la mayor pérdida que imaginar puedo", "ke ˈes la maʝˈoɾ pˈeɾðiða ke ˌimaxinˈaɾ pwˈeðo"),
            ("sin dejarla mover un paso", "sin dexˈaɾla moβˈeɾ ˈum pˈaso"),
            ("más ligero que el mesmo viento", "mˈas lixˈeɾo ke el mˈesmo βjˈɛnto"),
            ("que yo no tengo hecho el estómago a tagarninas", "ke ʝˈo nˈo tˈɛŋɡo ˈeʧo el estˈomaɣo a tˌaɣaɾnˈinas"),
            ("por salir desta confusión", "poɾ salˈiɾ ðˈesta kˌonfusjˈon"),
            ("me llamo guillermo y vivo en la ciudad de méxico", "me ʎˈamo ɣiʎˈeɾmo i βˈiβo en la θjuðˈad ðe mˈexiko"),
        ]
        for (text, expected) in cases {
            #expect(clause(text) == expected, "\(text)")
        }
    }

    @Test("낱말 규칙", arguments: [
        ("responsabilidad", "rˌesponsˌaβiliðˈad"), ("rápidamente", "rˈapiðamˈente"),
        ("cigüeña", "θˌiɣuˈeɲa"), ("guitarra", "ɡitˈara"), ("gente", "xˈɛnte"),
        ("hay", "ˈI"), ("rey", "rˈA"), ("causa", "kˈWsa"), ("muy", "mˈuj"), ("hoy", "ˈoɪ"),
        ("prohibir", "pɾˌoiβˈiɾ"), ("luego", "luˈeɣo"), ("criado", "kɾiˈaðo"), ("caliente", "kaljˈɛnte"),
        ("examen", "eksˈamen"), ("chico", "ʧˈiko"), ("año", "ˈaɲo"), ("apto", "ˈapːto"), ("ser", "sˈer"),
    ])
    func words(text: String, expected: String) {
        #expect(clause(text) == expected)
    }

    @Test("낱말 사이 동화는 절 안에서만")
    func sandhi() {
        #expect(clause("un beso") == "ˈum bˈeso")
        #expect(clause("un gato") == "ˈuŋ ɡˈato")
        #expect(clause("la verdad es") == "la βeɾðˈað ˈes")
        #expect(clause("la casa de") == "la kˈasa ðˈe")
        let (phonemes, _) = SpanishG2P().phonemize(text: "Un beso, un beso.")
        #expect(phonemes == "ˈum bˈeso, ˈum bˈeso.")
    }

    @Test("숫자·약어·기호", arguments: [
        ("21", ["veintiuno"]), ("100", ["cien"]), ("101", ["ciento", "uno"]),
        ("1.500", ["mil", "quinientos"]), ("2026", ["dos", "mil", "veintiséis"]),
        ("21000", ["veintiún", "mil"]), ("1000000", ["un", "millón"]),
        ("3,14", ["tres", "coma", "catorce"]), ("42", ["cuarenta+y+dos"]), ("0,05", ["cero", "coma", "cero", "cinco"]),
        ("007", ["cero", "cero", "siete"]),
    ])
    func numbers(raw: String, expected: [String]) {
        #expect(SpanishG2P.spokenNumber(raw) == expected)
    }

    @Test("문장: 구두점·토큰 계약")
    func sentence() throws {
        let text = "¡Hola! ¿Cómo estás? El Sr. García compró 3 kg de azúcar — «muy bien» — por 12,50 €."
        let (phonemes, tokens) = SpanishG2P().phonemize(text: text)
        #expect(phonemes.hasPrefix("ˈola! kˈomo estˈas? el seɲˈoɾ ɣaɾθˈia kompɾˈo tɾˈes kˌiloɣɾˈamos"))
        #expect(phonemes.contains("“mˈuj βjˈen”"))
        #expect(phonemes.hasSuffix("ˈeʊɾos."))
        // 토큰을 이어 붙이면 음소열이고, 원문 조각을 그대로 들고 있다(단어 타임스탬프의 전제).
        #expect(tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined() == phonemes)
        #expect(!phonemes.contains("  "))
        for token in tokens { #expect(String(text[token.tokenRange]) == token.text) }
        // 모든 음소 문자가 Kokoro vocab에 있어야 duration과 1:1로 맞는다.
        let tokenizer = try Tokenizer.loadFromBundle()
        #expect(tokenizer.encode(phonemes).count == phonemes.count + 2)
    }

    @Test("빈 입력·기호뿐인 입력·영문 섞임에서 죽지 않는다", arguments: [
        "", "   ", "***", "¿¡", "😀", "h", "WiFi & iPhone 15", "c'est façon", "ÁRBOL", "1.2.3.4", "999999999999999999999",
    ])
    func robustness(text: String) throws {
        let (phonemes, tokens) = SpanishG2P().phonemize(text: text)
        #expect(tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined() == phonemes)
        let tokenizer = try Tokenizer.loadFromBundle()
        #expect(tokenizer.encode(phonemes, maxLength: 100_000).count == phonemes.count + 2)
    }

    @Test("읽기 정규화", arguments: [
        ("Sale a las 8:30 y llega a las 14:05.", "sˈale a las ˈoʧo tɾˈAnta i ʎˈeɣa a las katˈoɾθe θˈeɾo θˈinko."),
        ("Cuesta $99 o 12,50 €.", "kwˈesta noβˌɛntainwˈeβe ðˈolaɾes o ðˈoθe kˈoma θinkwˈɛnta ˈeʊɾos."),
        ("El 75% aprobó.", "el setˌɛntaiθˈinko poɾ θjˈɛnto ˌapɾoβˈo."),
        ("Bajó a -5 °C.", "baxˈo a mˈenos θˈinko ɣɾˈaðos θˈelsjus."),
        ("El 3.º piso, puerta 2.ª.", "el teɾθˈeɾ pˈiso, pwˈeɾta seɣˈunda."),
        ("Fue el 22/12/2025.", "fwˈe el βˌAntiðˈos ðe ðiθjˈembɾe ðe ðˈos mˈil βˌAntiθˈinko."),
        ("Mide 1,75 m y pesa 1 kg.", "mˈiðe ˈuno kˈoma setˌɛntaiθˈinko mˈetɾos i pˈesa ˈun kˌiloɣɾˈamo."),
        ("Felipe VI reinó en el siglo XXI.", "felˈipe sˈeksto rAnˈo en el sˈiɣlo βAntjˈuno."),
        ("Isabel II y el Capítulo IV.", "ˌisaβˈel seɣˈunda i el kapˈitulo kwˈatɾo."),
        ("El ADN, la ONU y la UE.", "el ˈa ðˈe ˈene, la ˈonu i la ˈu ˈe."),
        ("Vive en EE. UU.", "bˈiβe en estˈaðos unˈiðos."),
        ("Visita www.ejemplo.com.", "bisˈita ˈuβe ðˈoβle ˈuβe ðˈoβle ˈuβe ðˈoβle pˈunto exˈemplo pˈunto kˈom."),
        ("C/ Mayor, n.º 5.", "kˈaʎe maʝˈoɾ, nˈumeɾo θˈinko."),
        ("El art. 14, etc. Luego sigue.", "el aɾtˈikulo katˈoɾθe, etθˈeteɾa. luˈeɣo sˈiɣe."),
        ("Pi vale 3,14159.", "pˈi βˈale tɾˈes kˈoma ˈuno kwˈatɾo ˈuno θˈinko nwˈeβe."),
        ("El pingüino deshonra el show.", "el pˌiŋɡuˈino ðesˈonra el ʧˈow."),
        ("MI VIDA EN EL MAR", "mi βˈiða en el mˈaɾ"),
    ])
    func normalization(text: String, expected: String) {
        #expect(SpanishG2P().phonemize(text: text).0 == expected)
    }
}

/// 실제 모델로 스페인어 보이스를 합성한다. `SevenStageEngineTests`와 같은 환경변수가 있을 때만 돈다.
@Suite("KokoroSevenStageEngine 스페인어")
struct SpanishEngineTests {
    private static var modelDir: URL? {
        ProcessInfo.processInfo.environment["KOKORO_7STAGE_MODELS"].map(URL.init(fileURLWithPath:))
    }
    private static var voiceDir: URL? {
        ProcessInfo.processInfo.environment["KOKORO_VOICES"].map(URL.init(fileURLWithPath:))
    }

    @Test("ef_dora·em_alex·em_santa 합성 + 단어 타임스탬프", .enabled(if: modelDir != nil && voiceDir != nil))
    func synthesize() throws {
        let engine = try KokoroSevenStageEngine(modelDirectory: Self.modelDir!, voicesDirectory: Self.voiceDir!)
        let text = "Hola, me llamo Dora. Hoy vamos a leer un libro muy interesante sobre la historia de España."
        for voice in ["ef_dora", "em_alex", "em_santa"] where engine.availableVoices.contains(voice) {
            let result = try engine.synthesize(text: text, voice: voice, speed: 1.0)
            print("\(voice): \(result.phonemes)")
            print(String(format: "  duration=%.2fs RTF=%.1fx timestamps=%d", result.duration, result.realTimeFactor, result.timestamps.count))
            #expect(result.duration > 3 && result.duration < 12)
            #expect(result.timestamps.map(\.text).contains("España"))
            let starts = result.timestamps.map(\.start)
            #expect(starts == starts.sorted())
            #expect((result.timestamps.last?.end ?? 0) <= result.duration + 0.05)
            if let out = ProcessInfo.processInfo.environment["KOKORO_SPANISH_WAV_DIR"] {
                try writeWAV(result.samples, to: URL(fileURLWithPath: out).appendingPathComponent("\(voice).wav"))
            }
        }
    }

    private func writeWAV(_ samples: [Float], to url: URL) throws {
        var data = Data()
        func le<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        let bytes = UInt32(samples.count * 2)
        data.append(contentsOf: Array("RIFF".utf8)); le(36 + bytes); data.append(contentsOf: Array("WAVEfmt ".utf8))
        le(UInt32(16)); le(UInt16(1)); le(UInt16(1)); le(UInt32(24_000)); le(UInt32(48_000)); le(UInt16(2)); le(UInt16(16))
        data.append(contentsOf: Array("data".utf8)); le(bytes)
        for s in samples { le(Int16(max(-1, min(1, s)) * 32767)) }
        try data.write(to: url)
    }
}
