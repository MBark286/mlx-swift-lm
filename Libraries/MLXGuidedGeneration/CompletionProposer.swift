// Copyright © 2026 Apple Inc.

/// What the completion walk asks the matcher. Every method is called with
/// the matcher's lock held.
protocol CompletionProbe {
    /// Whether the grammar can end at the current state.
    func canTerminate() throws -> Bool
    /// The bytes the grammar forces next; does not change the state.
    func jumpForward() -> [UInt8]
    /// Advances by `bytes` as one rollback step; on false the state is unchanged.
    func accept(_ bytes: [UInt8]) -> Bool
    func rollback(_ steps: Int) throws
}

/// Finds a short sequence of bytes that the grammar accepts from the current
/// state and that lets it end, and keeps its tokens ready.
struct CompletionProposer {
    struct Proposal: Equatable {
        var bytes: [UInt8]
        var tokens: [Int32]
    }

    /// The last proposal, with the value string it was made in, if any.
    private(set) var last: (bytes: [UInt8], stringInstance: Int?)?
    /// Bytes emitted since the last proposal.
    private(set) var bytesSinceLast: [UInt8] = []
    private var lastStartedInString = false
    private var tokenCache: [[UInt8]: [Int32]] = [:]
    /// Walks run so far; tests read it to tell reuse from a walk.
    private(set) var walkCount = 0
    /// Token ids the completion must never use. Special tokens join it when
    /// an encoding first picks them.
    private(set) var excluded: [Int32]
    /// Whether an id is a special token of the model, such as `<|im_start|>`.
    private let isSpecial: (Int32) -> Bool
    private var checkedIDs: Set<Int32> = []

    init(excluded: [Int32], isSpecial: @escaping (Int32) -> Bool = { _ in false }) {
        self.excluded = excluded
        self.isSpecial = isSpecial
    }

    mutating func record(stepBytes: [UInt8]) {
        bytesSinceLast += stepBytes
    }

    /// A completion from the state `tracker` describes, verified by the matcher,
    /// with its tokens; nil when there is none to offer here.
    mutating func propose(
        at tracker: JSONLexicalTracker, constraint: GrammarConstraint,
        tokenizer: GrammarTokenizer, remainingTokens: Int
    ) throws -> Proposal? {
        if let reused = try reuse(at: tracker, constraint: constraint) {
            return finish(reused, tracker: tracker, tokenizer: tokenizer)
        }
        let maxBytes = min(4096, 16 * max(remainingTokens, 0) + 16)
        walkCount += 1
        guard
            let bytes = try constraint.proposeCompletion(
                tracker: tracker, maxBytes: maxBytes, maxProbes: 4096)
        else { return nil }
        // Inside a model's string the loop never writes content: it only closes it,
        // or ends a value that the grammar forces up to the closing quote.
        if tracker.isInValueStringBody, bytes.first != 0x22,
            !Self.forcesClosingQuote(constraint.forcedBytes(), of: bytes)
        {
            return nil
        }
        guard Self.isValidUTF8(bytes) else { return nil }
        return finish(bytes, tracker: tracker, tokenizer: tokenizer)
    }

    private func reuse(at tracker: JSONLexicalTracker, constraint: GrammarConstraint) throws
        -> [UInt8]?
    {
        guard let last else { return nil }
        if tracker.isInValueStringBody {
            guard last.stringInstance == tracker.stringInstance, last.bytes.first == 0x22,
                try constraint.completes(with: last.bytes)
            else { return nil }
            return last.bytes
        }
        if tracker.scalar != nil { return nil }
        // After the model followed the last completion part of the way, reuse its
        // closing tail. Never reuse a tail that starts inside a value.
        let followed = Self.droppingStructuralWhitespace(
            bytesSinceLast, startsInString: lastStartedInString)
        guard !followed.isEmpty, followed.count < last.bytes.count,
            last.bytes.starts(with: followed)
        else { return nil }
        let rest = Array(last.bytes[followed.count...])
        guard rest.first == 0x7D || rest.first == 0x5D, try constraint.completes(with: rest)
        else { return nil }
        return rest
    }

    private mutating func finish(
        _ bytes: [UInt8], tracker: JSONLexicalTracker, tokenizer: GrammarTokenizer
    ) -> Proposal? {
        let tokens: [Int32]
        if let cached = tokenCache[bytes] {
            tokens = cached
        } else {
            guard let encoded = encode(bytes, tokenizer: tokenizer) else { return nil }
            tokenCache[bytes] = encoded
            tokens = encoded
        }
        let inString = tracker.isInValueStringBody
        last = (bytes, inString ? tracker.stringInstance : nil)
        lastStartedInString = inString
        bytesSinceLast = []
        return Proposal(bytes: bytes, tokens: tokens)
    }

    /// Encodes `bytes` without excluded ids, and again without any special
    /// token the encoding picked.
    private mutating func encode(_ bytes: [UInt8], tokenizer: GrammarTokenizer) -> [Int32]? {
        while true {
            guard let encoded = tokenizer.encode(bytes, excluding: excluded) else { return nil }
            var special: [Int32] = []
            for id in encoded where !checkedIDs.contains(id) {
                checkedIDs.insert(id)
                if isSpecial(id) { special.append(id) }
            }
            if special.isEmpty { return encoded }
            excluded += special
        }
    }

    // MARK: - Walk

    static let structuralOrder: [UInt8] = {
        let first = Array("}]\",:0123456789-fnt[{".utf8)
        let rest = (UInt8(0x21) ... 0x7E).filter { !first.contains($0) && $0 != 0x5C }
        return first + rest
    }()

    static let contentOrder: [UInt8] = {
        let letters = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".utf8)
        let first = [UInt8(0x22), 0x20] + letters
        let rest = (UInt8(0x21) ... 0x7E).filter { !first.contains($0) && $0 != 0x5C }
        return first + rest
    }()

    /// Greedy search for a completion on the real matcher. Takes forced
    /// bytes as they are, then one byte at a time in a fixed order, until the
    /// grammar can end. The matcher is always rolled back to where it was.
    static func walk(
        probe: some CompletionProbe, tracker: JSONLexicalTracker, maxBytes: Int, maxProbes: Int
    ) throws -> [UInt8]? {
        var kept = 0
        do {
            let result = try walkSteps(
                probe: probe, tracker: tracker, maxBytes: maxBytes, maxProbes: maxProbes,
                kept: &kept)
            try probe.rollback(kept)
            return result
        } catch {
            try? probe.rollback(kept)
            throw error
        }
    }

    private static func walkSteps(
        probe: some CompletionProbe, tracker: JSONLexicalTracker, maxBytes: Int,
        maxProbes: Int, kept: inout Int
    ) throws -> [UInt8]? {
        var out: [UInt8] = []
        var probes = 0
        var state = tracker
        var used: [UInt8: Int] = [:]
        var usedInstance = state.stringInstance

        func take(_ bytes: [UInt8]) {
            kept += 1
            out += bytes
            state.consume(bytes)
        }
        func tries(_ byte: UInt8) -> Bool {
            probes += 1
            return probe.accept([byte])
        }

        while true {
            if try probe.canTerminate() { return out }
            if out.count >= maxBytes || probes >= maxProbes { return nil }

            let forced = probe.jumpForward()
            if !forced.isEmpty {
                guard probe.accept(forced) else { return nil }
                take(forced)
                continue
            }

            if state.stringInstance != usedInstance || !state.isInStringBody {
                used = [:]
                usedInstance = state.stringInstance
            }
            let candidates = try order(for: state, probe: probe, probes: &probes)
            // Inside a string, a byte taken four times goes after the others.
            let inString = state.isInStringBody
            let fresh = inString ? candidates.filter { used[$0, default: 0] < 4 } : candidates
            let worn = inString ? candidates.filter { used[$0, default: 0] >= 4 } : []
            guard let byte = (fresh + worn).first(where: tries) else { return nil }
            take([byte])
            if inString { used[byte, default: 0] += 1 }
        }
    }

    /// Content order inside a string. Outside JSON (`lost`), content order when
    /// the matcher takes free text, else structural order.
    private static func order(
        for state: JSONLexicalTracker, probe: some CompletionProbe, probes: inout Int
    ) throws -> [UInt8] {
        if state.isInStringBody { return contentOrder }
        guard state.lost else { return structuralOrder }
        func accepts(_ byte: UInt8) throws -> Bool {
            probes += 1
            guard probe.accept([byte]) else { return false }
            try probe.rollback(1)
            return true
        }
        let freeText =
            try accepts(0x7F) || (accepts(0x7D) && accepts(0x5D))
            || (accepts(0x2C) && accepts(0x3A))
        return freeText ? contentOrder : structuralOrder
    }

    // MARK: - Helpers

    /// Whether `forced` reaches the string's closing quote and `bytes` starts with it.
    static func forcesClosingQuote(_ forced: [UInt8], of bytes: [UInt8]) -> Bool {
        var escaped = false
        for (index, byte) in forced.enumerated() {
            if escaped {
                escaped = false
            } else if byte == 0x5C {
                escaped = true
            } else if byte == 0x22 {
                return bytes.starts(with: forced[...index])
            }
        }
        return false
    }

    static func isValidUTF8(_ bytes: [UInt8]) -> Bool {
        Array(String(decoding: bytes, as: UTF8.self).utf8) == bytes
    }

    /// `bytes` without the whitespace that falls outside strings.
    static func droppingStructuralWhitespace(_ bytes: [UInt8], startsInString: Bool) -> [UInt8] {
        var kept: [UInt8] = []
        var inString = startsInString
        var escaped = false
        for byte in bytes {
            if inString {
                kept.append(byte)
                if escaped {
                    escaped = false
                } else if byte == 0x5C {
                    escaped = true
                } else if byte == 0x22 {
                    inString = false
                }
            } else if byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D {
                continue
            } else {
                kept.append(byte)
                if byte == 0x22 { inString = true }
            }
        }
        return kept
    }
}
