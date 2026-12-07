import Foundation
import Testing

@testable import KokoroCoreML

/// 스페인어 읽기 점검 하네스. 줄마다 한 발화로 합성해 WAV와 보고서(TSV)를 남긴다 — 귀로 듣거나 음성 인식으로
/// 되받아 적어 원문과 견줄 때 쓴다. 환경변수가 모두 있을 때만 돈다:
///   KOKORO_7STAGE_MODELS · KOKORO_VOICES · KOKORO_ES_CORPUS=<한 줄에 한 발화> · KOKORO_ES_OUT=<출력 폴더>
///   (선택) KOKORO_ES_VOICE=ef_dora
@Suite("스페인어 읽기 보고서")
struct SpanishReadingReportTests {
    private static let env = ProcessInfo.processInfo.environment
    private static var ready: Bool {
        ["KOKORO_7STAGE_MODELS", "KOKORO_VOICES", "KOKORO_ES_CORPUS", "KOKORO_ES_OUT"].allSatisfy { env[$0] != nil }
    }

    @Test("코퍼스 합성", .enabled(if: ready))
    func report() throws {
        let env = Self.env
        let engine = try KokoroSevenStageEngine(
            modelDirectory: URL(fileURLWithPath: env["KOKORO_7STAGE_MODELS"]!),
            voicesDirectory: URL(fileURLWithPath: env["KOKORO_VOICES"]!)
        )
        let voice = env["KOKORO_ES_VOICE"] ?? "ef_dora"
        let out = URL(fileURLWithPath: env["KOKORO_ES_OUT"]!)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let lines = try String(contentsOfFile: env["KOKORO_ES_CORPUS"]!, encoding: .utf8)
            .split(separator: "\n").map(String.init).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        let tokenizer = try Tokenizer.loadFromBundle()
        var report = "index\tseconds\tcharsPerSecond\ttimestamps\ttext\tphonemes\n"
        var total = 0.0, synth = 0.0
        for (index, line) in lines.enumerated() {
            let result = try engine.synthesize(text: line, voice: voice, speed: 1.0)
            // 음소가 전부 vocab에 있어야 duration·타임스탬프가 어긋나지 않는다.
            #expect(tokenizer.encode(result.phonemes, maxLength: 1_000_000).count == result.phonemes.count + 2, "\(line)")
            #expect(!result.samples.isEmpty, "\(line)")
            let finite = result.samples.allSatisfy { $0.isFinite }
            #expect(finite, "\(line)")
            let starts = result.timestamps.map(\.start)
            #expect(starts == starts.sorted(), "\(line)")
            #expect((result.timestamps.last?.end ?? 0) <= result.duration + 0.05, "\(line)")
            total += result.duration
            synth += result.synthesisTime
            let name = String(format: "%04d.wav", index + 1)
            try Self.writeWAV(result.samples, to: out.appendingPathComponent(name))
            report += "\(index + 1)\t\(String(format: "%.2f", result.duration))\t"
                + "\(String(format: "%.1f", Double(result.phonemes.count) / max(result.duration, 0.01)))\t"
                + "\(result.timestamps.count)\t\(line)\t\(result.phonemes)\n"
        }
        try report.write(to: out.appendingPathComponent("report.tsv"), atomically: true, encoding: .utf8)
        print(String(format: "발화 %d개 · 오디오 %.1f초 · 합성 %.1f초 (%.1f배속)", lines.count, total, synth, total / max(synth, 0.001)))
    }

    /// 문서 전체를 합성 없이 G2P만 돌려 토큰 계약·vocab을 확인하고 음소 표를 남긴다(모델 불필요).
    ///   KOKORO_ES_G2P_CORPUS=<한 줄에 한 문장> · KOKORO_ES_OUT=<출력 폴더>
    @Test("문서 전체 G2P", .enabled(if: env["KOKORO_ES_G2P_CORPUS"] != nil && env["KOKORO_ES_OUT"] != nil))
    func documentG2P() throws {
        let env = Self.env
        let out = URL(fileURLWithPath: env["KOKORO_ES_OUT"]!)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let lines = try String(contentsOfFile: env["KOKORO_ES_G2P_CORPUS"]!, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        let tokenizer = try Tokenizer.loadFromBundle()
        let g2p = SpanishG2P()
        var table = ""
        var longest = 0
        let start = Date()
        for line in lines {
            let (phonemes, tokens) = g2p.phonemize(text: line)
            #expect(tokens.map { ($0.phonemes ?? "") + $0.whitespace }.joined() == phonemes, "\(line)")
            #expect(tokenizer.encode(phonemes, maxLength: 1_000_000).count == phonemes.count + 2, "\(line)")
            #expect(!phonemes.contains("  "), "\(line)")
            for token in tokens { #expect(String(line[token.tokenRange]) == token.text) }
            longest = max(longest, phonemes.count)
            table += "\(line)\t\(phonemes)\n"
        }
        try table.write(to: out.appendingPathComponent("g2p.tsv"), atomically: true, encoding: .utf8)
        print(String(format: "문장 %d개 · G2P %.2f초 · 가장 긴 음소열 %d", lines.count, Date().timeIntervalSince(start), longest))
    }

    static func writeWAV(_ samples: [Float], to url: URL) throws {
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
