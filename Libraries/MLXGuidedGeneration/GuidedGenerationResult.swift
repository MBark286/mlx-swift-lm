// Copyright © 2026 Apple Inc.

import MLX

/// The closing zones of `GuidedGenerationLoop.run`, for a `generate` call
/// where the budget guard is off or does not arm.
public struct GuidedLegacyZones {
    /// Tokens before the cap at which the soft bias toward closing tokens starts.
    public var completionReserve: Int
    /// Tokens before the cap at which closing tokens are forced; 0 disables it.
    public var hardReserve: Int
    /// The bias toward closing tokens, from `ClosingTokenBias.compute`.
    public var closingBias: MLXArray

    public init(completionReserve: Int, hardReserve: Int, closingBias: MLXArray) {
        self.completionReserve = completionReserve
        self.hardReserve = hardReserve
        self.closingBias = closingBias
    }
}

/// How a `GuidedGenerationLoop.generate` call ended.
public struct GuidedGenerationResult: Sendable, Equatable {
    /// Whether the budget guard ran, and why not when it did not.
    public struct GuardStatus: RawRepresentable, Hashable, Sendable {
        public let rawValue: String
        public init(rawValue: String) { self.rawValue = rawValue }

        /// The guard ran for the whole generation.
        public static let active = GuardStatus(rawValue: "active")
        /// The caller passed `budgetGuard: false`.
        public static let notRequested = GuardStatus(rawValue: "notRequested")
        /// No completion was found at the start, so the closing zones ran.
        public static let noCompletion = GuardStatus(rawValue: "noCompletion")
        /// The shortest completion found at the start needs more than `maxTokens`.
        public static let budgetBelowMinimum = GuardStatus(rawValue: "budgetBelowMinimum")
        /// The grammar knows no stop token, so it cannot be ended on purpose.
        public static let stopTokenUnregistered = GuardStatus(rawValue: "stopTokenUnregistered")
    }

    /// Tokens in the output: sampled, fast-forward and forced.
    public let tokenCount: Int
    /// Whether the output is a complete sentence of the grammar.
    public let isComplete: Bool
    /// Whether `emit` returned false.
    public let stoppedByConsumer: Bool
    public let guardStatus: GuardStatus
    /// Tokens of the completion verified at the start, when one was found.
    public let minimumTokens: Int?
    /// How the guard closed the output, or nil when the model ended it.
    public let closure: GuidedBudgetClosure?
}

/// How the budget guard closed an output.
public struct GuidedBudgetClosure: Sendable, Equatable {
    /// What the model was writing where the guard cut.
    public struct Cut: RawRepresentable, Hashable, Sendable {
        public let rawValue: String
        public init(rawValue: String) { self.rawValue = rawValue }

        /// A string value was cut.
        public static let string = Cut(rawValue: "string")
        /// A scalar value was dropped; in practice the root value had not started.
        public static let value = Cut(rawValue: "value")
        /// The model wanted more in the container, or it is not known.
        public static let structure = Cut(rawValue: "structure")
        /// The model's own bytes closed the document.
        public static let none = Cut(rawValue: "none")
    }

    /// Why the guard closed the output.
    public struct Reason: RawRepresentable, Hashable, Sendable {
        public let rawValue: String
        public init(rawValue: String) { self.rawValue = rawValue }

        /// The model's next tokens would not leave room for the closing tokens.
        public static let budget = Reason(rawValue: "budget")
        /// The sampler chose a token the grammar does not allow, or none was allowed.
        public static let invalidSample = Reason(rawValue: "invalidSample")
    }

    public let cut: Cut
    public let reason: Reason
    /// RFC 6901 pointer to where the cut was decided; "" is the root.
    public let path: String
    /// Values the loop wrote in full; what the model had started of them, if anything, was discarded.
    public let synthesizedPaths: [String]
    /// Tokens the loop wrote to close the output.
    public let forcedTokenCount: Int
    /// Tokens fed to the model in held steps that the guard dropped.
    public let discardedTokenCount: Int
}
