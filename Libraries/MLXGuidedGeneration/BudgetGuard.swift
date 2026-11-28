// Copyright © 2026 Apple Inc.

/// The budget guard's state between steps of the guided loop.
///
/// The loop keeps a verified completion ready that fits in the tokens left.
/// Steps after the last checkpoint are held: fed to the model but not yet
/// emitted. When the model's next tokens would not leave room for the
/// completion, the loop rolls the held steps back and writes the completion.
struct BudgetGuard {
    /// A place where the output can end: the state after `count` tokens and a
    /// verified completion from there.
    struct Checkpoint {
        var tracker: JSONLexicalTracker
        var count: Int
        var bytes: [UInt8]
        var tokens: [Int32]
        /// Held steps this checkpoint covers, from the first held one.
        var coveredSteps: Int
    }

    /// One accepted step: a sampled token and its fast-forward tokens.
    struct Step {
        var tokenIDs: [Int]
        var bytes: [UInt8]
    }

    /// The last checkpoint; everything up to it is emitted.
    var firm: Checkpoint
    /// A checkpoint after a number the model could still make longer.
    var soft: Checkpoint?
    var held: [Step] = []
    /// Tokens emitted and held.
    var count = 0
    var tracker = JSONLexicalTracker()
    var proposer: CompletionProposer

    init(start: CompletionProposer.Proposal, proposer: CompletionProposer) {
        self.firm = Checkpoint(
            tracker: JSONLexicalTracker(), count: 0, bytes: start.bytes, tokens: start.tokens,
            coveredSteps: 0)
        self.proposer = proposer
    }

    /// The bytes the model wanted after `checkpoint`: held steps, then `extra`.
    func wanted(after checkpoint: Checkpoint, extra: [UInt8]) -> [UInt8] {
        held[checkpoint.coveredSteps...].flatMap(\.bytes) + extra
    }

    /// The checkpoint the forced phase closes from. A soft checkpoint only
    /// when the next wanted byte shows the number was complete.
    func target(extra: [UInt8]) -> (checkpoint: Checkpoint, isSoft: Bool) {
        if let soft, let next = wanted(after: soft, extra: extra).first,
            !Self.numberBytes.contains(next)
        {
            return (soft, true)
        }
        return (firm, false)
    }

    static let numberBytes = Set(Array("0123456789+-.eE".utf8))

    // MARK: - Signal

    /// What the model was writing where the guard cut, and the path of that
    /// point. It follows `wanted` from `tracker`, skipping whitespace outside
    /// strings, until a byte the completion does not share.
    static func classify(
        _ tracker: JSONLexicalTracker, wanted: [UInt8], completion: [UInt8]
    ) -> (cut: GuidedBudgetClosure.Cut, path: String) {
        var state = tracker
        var rest = wanted[...]
        // A completion that starts inside the model's string ends a value the
        // grammar forces: the string is complete.
        var forcedTail =
            tracker.isInValueStringBody && completion.first != 0x22
            ? closingTail(of: completion) : nil
        while true {
            if !state.isInStringBody {
                while let byte = rest.first, [0x20, 0x09, 0x0A, 0x0D].contains(byte) {
                    rest = rest.dropFirst()
                }
            }
            if state.done { return (.none, state.path) }
            if !state.rootStarted { return (.value, "") }
            if state.lost { return (.structure, state.path) }
            switch state.scalar {
            case .string(false, .body, _, _)?:
                if rest.first == 0x22 {
                    state.consume([rest.removeFirst()])
                } else if let tail = forcedTail {
                    state.consume(tail)
                    rest = rest.dropFirst(min(tail.count, rest.count))
                    forcedTail = nil
                } else {
                    return (.string, state.path)
                }
            case .number?:
                guard let next = rest.first, !numberBytes.contains(next) else {
                    return (.value, state.path)
                }
                // The next byte closes the number; the container reads it.
                state.consume([rest.removeFirst()])
            case nil:
                let closing: UInt8
                if case .object? = state.stack.last { closing = 0x7D } else { closing = 0x5D }
                guard rest.first == closing else { return (.structure, state.path) }
                state.consume([rest.removeFirst()])
            default:
                // Not a clean place; checkpoints never start here.
                return (.structure, state.path)
            }
        }
    }

    /// The paths of the values `completion` begins at the checkpoint's depth
    /// or above, in order.
    static func synthesizedPaths(from tracker: JSONLexicalTracker, completion: [UInt8])
        -> [String]
    {
        var state = tracker
        var paths: [String] = []
        for byte in completion {
            let segments = state.segments.count
            let depth = state.depth
            let rootStarted = state.rootStarted
            state.consume([byte])
            let began = state.segments.count > segments || (!rootStarted && state.rootStarted)
            if began, depth <= tracker.depth { paths.append(state.path) }
        }
        return paths
    }

    /// `bytes` up to and including the first quote not escaped by `\`.
    static func closingTail(of bytes: [UInt8]) -> [UInt8]? {
        var escaped = false
        for (index, byte) in bytes.enumerated() {
            if escaped {
                escaped = false
            } else if byte == 0x5C {
                escaped = true
            } else if byte == 0x22 {
                return Array(bytes[...index])
            }
        }
        return nil
    }
}
