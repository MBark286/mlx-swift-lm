// Copyright © 2026 Apple Inc.

/// How safe it is to close the JSON right after the bytes seen so far.
enum Cleanliness: Equatable, Sendable {
    /// A clean place: nothing the model wrote can still change meaning.
    case firm
    /// After a complete number that the model could still make longer.
    case soft
    /// Inside a key, an escape, a partial character, or an unfinished value.
    case none
}

/// A small JSON lexer that follows emitted bytes without knowing the schema.
///
/// It tells whether the current state is a clean place to close the JSON,
/// and the RFC 6901 path of the open value. Whitespace between tokens never
/// changes the state, because the grammar allows any whitespace there.
struct JSONLexicalTracker: Sendable {
    enum ObjectPhase: Equatable, Sendable {
        case afterOpen, inKey, afterKey, afterColon, inValue, afterValue, afterComma
    }
    enum ArrayPhase: Equatable, Sendable { case afterOpen, inValue, afterValue, afterComma }
    enum Container: Equatable, Sendable {
        case object(ObjectPhase)
        case array(ArrayPhase, index: Int)
    }
    enum StringSub: Equatable, Sendable {
        case body, escape
        case hex(remaining: Int, value: UInt32)
        case utf8(remaining: Int)
    }
    enum Scalar: Equatable, Sendable {
        case string(isKey: Bool, sub: StringSub, highSurrogatePending: Bool, keyBytes: [UInt8])
        case number([UInt8])
        /// `true`, `false` or `null`.
        case literal(target: [UInt8], matched: Int)
    }
    struct Events: Equatable, Sendable {
        /// The first byte of the call closed a number.
        var firstByteClosedScalar = false
    }

    var stack: [Container] = []
    /// RFC 6901 segments of the open values, already escaped.
    var segments: [String] = []
    var scalar: Scalar?
    var rootStarted = false
    var done = false
    var lost = false
    /// Grows by one every time a value string opens.
    var stringInstance = 0
    /// The last closed key, until its value begins.
    private var pendingKey: [UInt8] = []

    var depth: Int { stack.count }

    var path: String {
        segments.isEmpty ? "" : "/" + segments.joined(separator: "/")
    }

    var isInStringBody: Bool {
        if case .string(_, .body, _, _)? = scalar { return true }
        return false
    }

    var isInValueStringBody: Bool {
        if case .string(false, .body, _, _)? = scalar { return true }
        return false
    }

    var cleanliness: Cleanliness {
        if lost || !rootStarted || done { return .firm }
        switch scalar {
        case .string(let isKey, let sub, let pending, _)?:
            return !isKey && sub == .body && !pending ? .firm : .none
        case .number(let text)?:
            return Self.isCompleteNumber(text) ? .soft : .none
        case .literal?:
            return .none
        case nil:
            switch stack.last {
            case .object(.afterOpen)?, .object(.afterValue)?, .array(.afterOpen, _)?,
                .array(.afterValue, _)?:
                return .firm
            default:
                return .none
            }
        }
    }

    @discardableResult
    mutating func consume<S: Sequence>(_ bytes: S) -> Events where S.Element == UInt8 {
        var events = Events()
        var isFirst = true
        for byte in bytes {
            if step(byte), isFirst {
                events.firstByteClosedScalar = true
            }
            isFirst = false
        }
        return events
    }

    // MARK: - Steps

    /// Consumes one byte; returns whether it closed a number.
    private mutating func step(_ byte: UInt8) -> Bool {
        if lost { return false }
        switch scalar {
        case .string(let isKey, let sub, let pending, let keyBytes)?:
            stringStep(byte, isKey: isKey, sub: sub, pending: pending, keyBytes: keyBytes)
            return false
        case .number(let text)?:
            if Self.numberBytes.contains(byte) {
                scalar = .number(text + [byte])
                return false
            }
            scalar = nil
            valueCompleted()
            _ = step(byte)
            return true
        case .literal(let target, let matched)?:
            guard byte == target[matched] else {
                lost = true
                return false
            }
            if matched + 1 == target.count {
                scalar = nil
                valueCompleted()
            } else {
                scalar = .literal(target: target, matched: matched + 1)
            }
            return false
        case nil:
            structuralStep(byte)
            return false
        }
    }

    private mutating func stringStep(
        _ byte: UInt8, isKey: Bool, sub: StringSub, pending: Bool, keyBytes: [UInt8]
    ) {
        // Keys keep their bytes as written, escapes included.
        let key = isKey && !(sub == .body && byte == 0x22) ? keyBytes + [byte] : keyBytes
        func next(_ sub: StringSub, _ pending: Bool) {
            scalar = .string(isKey: isKey, sub: sub, highSurrogatePending: pending, keyBytes: key)
        }
        switch sub {
        case .body:
            switch byte {
            case 0x22:
                scalar = nil
                if isKey {
                    pendingKey = keyBytes
                    setTop(.object(.afterKey))
                } else {
                    valueCompleted()
                }
            case 0x5C: next(.escape, pending)
            case 0xC0 ... 0xDF: next(.utf8(remaining: 1), false)
            case 0xE0 ... 0xEF: next(.utf8(remaining: 2), false)
            case 0xF0 ... 0xF7: next(.utf8(remaining: 3), false)
            default: next(.body, false)
            }
        case .escape:
            next(byte == 0x75 ? .hex(remaining: 4, value: 0) : .body, byte == 0x75 && pending)
        case .hex(let remaining, let value):
            guard let digit = Self.hexValue(byte) else {
                lost = true
                return
            }
            let updated = value << 4 | digit
            if remaining == 1 {
                next(.body, (0xD800 ... 0xDBFF).contains(updated))
            } else {
                next(.hex(remaining: remaining - 1, value: updated), pending)
            }
        case .utf8(let remaining):
            if (0x80 ... 0xBF).contains(byte) {
                next(remaining == 1 ? .body : .utf8(remaining: remaining - 1), false)
            } else {
                // Not a continuation byte: back to the body, and read it again.
                scalar = .string(
                    isKey: isKey, sub: .body, highSurrogatePending: false, keyBytes: keyBytes)
                stringStep(byte, isKey: isKey, sub: .body, pending: false, keyBytes: keyBytes)
            }
        }
    }

    private mutating func structuralStep(_ byte: UInt8) {
        if Self.isWhitespace(byte) { return }
        if done {
            lost = true
            return
        }
        guard let top = stack.last else {
            rootStarted = true
            beginValue(byte, segment: nil)
            return
        }
        switch top {
        case .object(.afterOpen):
            if byte == 0x22 {
                openKey()
            } else if byte == 0x7D {
                closeContainer()
            } else {
                lost = true
            }
        case .object(.afterKey):
            if byte == 0x3A { setTop(.object(.afterColon)) } else { lost = true }
        case .object(.afterColon):
            setTop(.object(.inValue))
            beginValue(byte, segment: Self.escapeSegment(pendingKey))
        case .object(.afterValue):
            if byte == 0x2C {
                setTop(.object(.afterComma))
            } else if byte == 0x7D {
                closeContainer()
            } else {
                lost = true
            }
        case .object(.afterComma):
            if byte == 0x22 { openKey() } else { lost = true }
        case .array(.afterOpen, _):
            if byte == 0x5D {
                closeContainer()
            } else {
                setTop(.array(.inValue, index: 0))
                beginValue(byte, segment: "0")
            }
        case .array(.afterValue, let index):
            if byte == 0x2C {
                setTop(.array(.afterComma, index: index))
            } else if byte == 0x5D {
                closeContainer()
            } else {
                lost = true
            }
        case .array(.afterComma, let index):
            setTop(.array(.inValue, index: index + 1))
            beginValue(byte, segment: String(index + 1))
        case .object(.inKey), .object(.inValue), .array(.inValue, _):
            // A value or key is open, so a scalar or a child container handles the byte.
            lost = true
        }
    }

    private mutating func beginValue(_ byte: UInt8, segment: String?) {
        switch byte {
        case 0x7B: stack.append(.object(.afterOpen))
        case 0x5B: stack.append(.array(.afterOpen, index: 0))
        case 0x22:
            scalar = .string(isKey: false, sub: .body, highSurrogatePending: false, keyBytes: [])
            stringInstance += 1
        case 0x2D, 0x30 ... 0x39: scalar = .number([byte])
        case 0x74: scalar = .literal(target: Array("true".utf8), matched: 1)
        case 0x66: scalar = .literal(target: Array("false".utf8), matched: 1)
        case 0x6E: scalar = .literal(target: Array("null".utf8), matched: 1)
        default:
            lost = true
            return
        }
        if let segment { segments.append(segment) }
    }

    private mutating func openKey() {
        setTop(.object(.inKey))
        scalar = .string(isKey: true, sub: .body, highSurrogatePending: false, keyBytes: [])
    }

    private mutating func closeContainer() {
        stack.removeLast()
        valueCompleted()
    }

    private mutating func valueCompleted() {
        if stack.isEmpty {
            done = true
            return
        }
        segments.removeLast()
        switch stack.last {
        case .object?: setTop(.object(.afterValue))
        case .array(_, let index)?: setTop(.array(.afterValue, index: index))
        case nil: break
        }
    }

    private mutating func setTop(_ container: Container) {
        stack[stack.count - 1] = container
    }

    // MARK: - Byte classes

    private static let numberBytes = Set(Array("0123456789+-.eE".utf8))

    private static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }

    private static func hexValue(_ byte: UInt8) -> UInt32? {
        switch byte {
        case 0x30 ... 0x39: UInt32(byte - 0x30)
        case 0x41 ... 0x46: UInt32(byte - 0x41 + 10)
        case 0x61 ... 0x66: UInt32(byte - 0x61 + 10)
        default: nil
        }
    }

    /// `~` is written `~0` and `/` is written `~1` (RFC 6901).
    private static func escapeSegment(_ key: [UInt8]) -> String {
        var escaped: [UInt8] = []
        for byte in key {
            switch byte {
            case 0x7E: escaped += [0x7E, 0x30]
            case 0x2F: escaped += [0x7E, 0x31]
            default: escaped.append(byte)
            }
        }
        return String(decoding: escaped, as: UTF8.self)
    }

    /// Matches `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
    static func isCompleteNumber(_ text: [UInt8]) -> Bool {
        var index = 0
        func digits() -> Int {
            let start = index
            while index < text.count, (0x30 ... 0x39).contains(text[index]) { index += 1 }
            return index - start
        }
        if index < text.count, text[index] == 0x2D { index += 1 }
        guard index < text.count else { return false }
        if text[index] == 0x30 {
            index += 1
        } else if digits() == 0 {
            return false
        }
        if index < text.count, text[index] == 0x2E {
            index += 1
            if digits() == 0 { return false }
        }
        if index < text.count, text[index] == 0x65 || text[index] == 0x45 {
            index += 1
            if index < text.count, text[index] == 0x2B || text[index] == 0x2D { index += 1 }
            if digits() == 0 { return false }
        }
        return index == text.count
    }
}
