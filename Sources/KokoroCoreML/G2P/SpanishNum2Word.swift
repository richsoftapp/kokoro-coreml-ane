import Foundation

/// 스페인어 기수 읽기(0 ~ 999 999 999 999). 낱말은 [[SpanishPhonemizer]]가 그대로 음소로 바꾼다.
enum SpanishNum2Word {
    private static let units = [
        "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
        "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve",
        "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis",
        "veintisiete", "veintiocho", "veintinueve",
    ]
    private static let tens = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
    private static let hundreds = [
        "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
        "seiscientos", "setecientos", "ochocientos", "novecientos",
    ]

    /// 한 자리씩 읽기(전화번호·소수부의 앞자리 0·범위를 넘는 수).
    static func digits(_ text: String) -> [String] {
        text.compactMap { $0.wholeNumberValue }.map { units[$0] }
    }

    static func words(_ value: Int) -> [String] {
        guard value >= 0, value < 1_000_000_000_000 else { return digits(String(value)) }
        if value < 30 { return [units[value]] }
        if value < 100 {
            let rest = value % 10
            // 31~99는 한 낱말처럼 이어 읽는다(treinta y cinco → tɾˌAntaiθˈinko). `+`는 [[SpanishPhonemizer]]가
            // 풀어, 앞 낱말의 강세를 부강세로 낮춰 붙인다.
            return rest == 0 ? [tens[value / 10]] : [tens[value / 10] + "+y+" + units[rest]]
        }
        if value == 100 { return ["cien"] }
        if value < 1000 {
            let rest = value % 100
            return [hundreds[value / 100]] + (rest == 0 ? [] : words(rest))
        }
        if value < 1_000_000 {
            let thousands = value / 1000, rest = value % 1000
            // "uno mil"이 아니라 "mil", 21 000은 "veintiún mil".
            let head = thousands == 1 ? [] : beforeNoun(words(thousands))
            return head + ["mil"] + (rest == 0 ? [] : words(rest))
        }
        let millions = value / 1_000_000, rest = value % 1_000_000
        let head = millions == 1 ? ["un", "millón"] : beforeNoun(words(millions)) + ["millones"]
        return head + (rest == 0 ? [] : words(rest))
    }

    /// 명사(mil·millones) 앞에서 uno → un, veintiuno → veintiún.
    private static func beforeNoun(_ words: [String]) -> [String] {
        guard let last = words.last else { return words }
        var words = words
        if last == "uno" { words[words.count - 1] = "un" }
        if last == "veintiuno" { words[words.count - 1] = "veintiún" }
        return words
    }
}
