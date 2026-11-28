// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon

/// Runs grammar-constrained generation with fast-forward token support.
///
/// When the grammar forces deterministic tokens (e.g. JSON structural
/// characters `{`, `}`, `,`, `:`), they're fed through the model one at
/// a time to update the KV cache, after the sampled token that preceded
/// them. Each pass uses the optimized T_q=1 Metal kernel.
///
/// The loop overlaps grammar mask computation (CPU) with the model forward
/// pass (GPU). After committing a token, the grammar state is ready for the
/// next mask computation. We compute it while the GPU processes the forward
/// pass, hiding the ~50us CPU cost behind the 10-100ms GPU latency.
///
/// This is a self-contained loop that has direct access to the grammar state
/// and can inject fast-forwarded tokens into both the output stream and the
/// KV cache.
public enum GuidedGenerationLoop {

    private static let logger = MLXLogger(label: "GuidedGenerationLoop")

    /// Result of a single generation step.
    enum StepResult {
        /// A sampled token (normal generation).
        case token(Int)
        /// A batch of tokens: the sampled token followed by fast-forward tokens.
        case tokenBatch([Int])
        /// Generation should stop (grammar accepted or error).
        case stop
    }

    /// Runs the guided generation loop, yielding text deltas through `emit`.
    ///
    /// Overlaps grammar mask computation with GPU forward passes: after
    /// committing a token, the next mask is computed on the CPU while the
    /// model forward pass runs on the GPU.
    ///
    /// - Parameters:
    ///   - input: Prepared model input (prompt already tokenized)
    ///   - context: Model context (model, tokenizer, configuration)
    ///   - constraint: The xgrammar constraint (must have `fastForward: true`).
    ///     Build its `GrammarTokenizer` with every id this loop stops on as
    ///     `stopTokenIds`; the loop logs a warning when one is missing.
    ///   - maxTokens: Maximum tokens to generate
    ///   - completionReserve: Number of tokens before maxTokens at which closing
    ///     bias activates. When `tokenCount >= maxTokens - completionReserve`,
    ///     the bias nudges sampling toward JSON-closing tokens.
    ///   - hardReserve: Number of tokens before maxTokens at which a *hard*
    ///     closing zone activates: closing tokens are forced and all others
    ///     suppressed (plus an EOS penalty), more aggressively than
    ///     `completionReserve`'s soft nudge. Defaults to 0, which disables it.
    ///   - vocabSize: Number of tokens in the grammar's vocabulary. May differ
    ///     from the model's logit dimension (e.g. added special tokens beyond
    ///     the embedding size). Used to correctly interpret the grammar bitmask.
    ///   - kvCache: Typed KV-cache capacity and compression configuration. Prefer
    ///     this over the legacy scalar quantization parameters.
    ///   - kvBits: Bit width for KV-cache quantization, or nil to disable. When
    ///     set, the KV cache is quantized after each forward pass to reduce
    ///     memory use, mirroring the unconstrained `TokenIterator`. nil is a
    ///     no-op, so models that don't quantize are unaffected.
    ///   - kvGroupSize: Group size for KV-cache quantization (default 64, matching
    ///     `GenerateParameters`). Only used when `kvBits` is non-nil.
    ///   - quantizedKVStart: Token offset at which quantization begins (default 0).
    ///     Only used when `kvBits` is non-nil.
    ///   - closingBias: Pre-computed logit bias array favoring closing tokens
    ///     (from `ClosingTokenBias.compute`). Nil disables forced completion.
    ///   - whitespaceBias: Pre-computed negative logit bias array penalizing
    ///     whitespace-only tokens (from `WhitespaceTokenBias.compute`). Nil
    ///     disables whitespace suppression.
    ///   - whitespaceTokenIDs: Set of token IDs classified as whitespace-only.
    ///     Used by the run tracker to detect consecutive whitespace runs.
    ///   - diagnosticLog: When true, flush the grammar constraint's diagnostic
    ///     logs after the run completes. Defaults to false.
    ///   - logitProcessor: Optional processor, such as
    ///     `GenerateParameters.processor()` for repetition, presence and
    ///     frequency penalties. It processes the raw logits before the grammar
    ///     mask. As in `TokenIterator`, `didSample` sees every sampled token,
    ///     including a stop token, and `didEmit` every token in the output.
    ///     Fast-forward tokens get both calls but are not processed or sampled.
    ///   - logitSampler: Sampler applied to the masked logits, such as
    ///     `GenerateParameters.sampler()` for temperature, top-p, top-k and
    ///     min-p. Nil samples greedily.
    ///   - prefill: Prompt prefill parameters (step size, chunking strategy,
    ///     progress callback). Defaults to a 512-token step with balanced
    ///     chunking.
    ///   - emit: Callback for each text delta. Return `false` to stop.
    /// - Returns: Total number of tokens generated (including FF tokens).
    /// - Throws: `GuidedGenerationError.incompleteOutput` if maxTokens is
    ///   exhausted and the grammar cannot stop after the emitted tokens.
    ///   `GuidedGenerationError.prematureEOS` if the model emits EOS
    ///   before the grammar accepts.
    ///   `GuidedGenerationError.noAllowedToken` if the grammar allows no
    ///   token the model can produce; the sampler is not called.
    @discardableResult
    public static func run(
        input: LMInput,
        context: ModelContext,
        constraint: GrammarConstraint,
        maxTokens: Int,
        vocabSize: Int,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        completionReserve: Int = 64,
        hardReserve: Int = 0,
        closingBias: MLXArray? = nil,
        whitespaceBias: MLXArray? = nil,
        whitespaceTokenIDs: Set<Int> = [],
        diagnosticLog: Bool = false,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil,
        prefill: PrefillParameters = .init(stepSize: PrefillParameters.defaultStepSize),
        emit: (String) -> Bool
    ) throws -> Int {
        let outcome = try core(
            input: input, context: context, constraint: constraint, maxTokens: maxTokens,
            vocabSize: vocabSize, kvCache: kvCache, kvBits: kvBits, kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart,
            policy: .legacy(
                completionReserve: completionReserve, hardReserve: hardReserve,
                closingBias: closingBias),
            whitespaceBias: whitespaceBias, whitespaceTokenIDs: whitespaceTokenIDs,
            diagnosticLog: diagnosticLog, logitProcessor: logitProcessor,
            logitSampler: logitSampler, prefill: prefill, emit: emit)

        // At the cap the output is incomplete (e.g., truncated JSON) unless
        // the emitted tokens already let the grammar stop.
        if !outcome.grammarStopped && outcome.tokenCount >= maxTokens,
            try !zonesOutputIsComplete(outcome, constraint: constraint, maxTokens: maxTokens)
        {
            throw GuidedGenerationError.incompleteOutput
        }

        return outcome.tokenCount
    }

    /// Runs guided generation with a budget guard that always ends the output
    /// as a complete sentence of the grammar within `maxTokens`.
    ///
    /// The loop keeps ready a completion that the grammar verified from the
    /// last clean place in the output and that fits in the tokens left. When the
    /// model's next tokens would not leave room for it, the loop drops the steps
    /// after that place and writes the completion instead of sampling.
    /// ``GuidedGenerationResult/closure`` describes what was cut.
    ///
    /// The guard arms only when the grammar knows a stop token and a completion
    /// from the start fits in `maxTokens`; ``GuidedGenerationResult/guardStatus``
    /// tells. Otherwise, and with `budgetGuard: false`, the loop runs as `run`
    /// does, with the closing zones of `legacyZones` (none when nil).
    ///
    /// The guarantee assumes that xgrammar's rollback restores the matcher
    /// exactly. That does not hold for grammars with token budget rules
    /// (`max_tokens`), which JSON schemas never produce.
    ///
    /// Takes the same parameters as `run`, with `budgetGuard` and `legacyZones`
    /// in place of the closing zone parameters. The constraint must be at the
    /// grammar's start.
    ///
    /// - Returns: How the generation ended. It never throws
    ///   `GuidedGenerationError.incompleteOutput`: it returns
    ///   `isComplete == false` instead.
    /// - Throws: `CancellationError`, and the other errors of `run` on the
    ///   path without the guard.
    @discardableResult
    public static func generate(
        input: LMInput,
        context: ModelContext,
        constraint: GrammarConstraint,
        maxTokens: Int,
        vocabSize: Int,
        kvCache: KVCacheConfiguration? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        quantizedKVStart: Int = 0,
        budgetGuard: Bool = true,
        legacyZones: GuidedLegacyZones? = nil,
        whitespaceBias: MLXArray? = nil,
        whitespaceTokenIDs: Set<Int> = [],
        diagnosticLog: Bool = false,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil,
        prefill: PrefillParameters = .init(stepSize: PrefillParameters.defaultStepSize),
        emit: (String) -> Bool
    ) throws -> GuidedGenerationResult {
        var status = GuidedGenerationResult.GuardStatus.notRequested
        var minimumTokens: Int?
        var policy = Policy.legacy(
            completionReserve: legacyZones?.completionReserve ?? 0,
            hardReserve: legacyZones?.hardReserve ?? 0, closingBias: legacyZones?.closingBias)
        if budgetGuard {
            let armed = try armGuard(context: context, constraint: constraint, maxTokens: maxTokens)
            status = armed.status
            minimumTokens = armed.minimumTokens
            if let guarded = armed.guard { policy = .guarded(guarded) }
        }

        let outcome = try core(
            input: input, context: context, constraint: constraint, maxTokens: maxTokens,
            vocabSize: vocabSize, kvCache: kvCache, kvBits: kvBits, kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart, policy: policy,
            whitespaceBias: whitespaceBias, whitespaceTokenIDs: whitespaceTokenIDs,
            diagnosticLog: diagnosticLog, logitProcessor: logitProcessor,
            logitSampler: logitSampler, prefill: prefill, emit: emit)

        let isComplete: Bool
        if case .guarded = policy {
            isComplete = outcome.grammarStopped && !outcome.consumerStopped
        } else {
            isComplete = try zonesOutputIsComplete(
                outcome, constraint: constraint, maxTokens: maxTokens)
        }
        return GuidedGenerationResult(
            tokenCount: outcome.tokenCount, isComplete: isComplete,
            stoppedByConsumer: outcome.consumerStopped, guardStatus: status,
            minimumTokens: minimumTokens, closure: outcome.closure)
    }

    /// Arms the budget guard before the prefill, or says why it cannot.
    private static func armGuard(
        context: ModelContext, constraint: GrammarConstraint, maxTokens: Int
    ) throws -> (
        status: GuidedGenerationResult.GuardStatus, minimumTokens: Int?, guard: BudgetGuard?
    ) {
        guard !constraint.stopTokenIDs.isEmpty else { return (.stopTokenUnregistered, nil, nil) }
        let tokenizer = context.tokenizer
        let grammarTokenizer = constraint.grammarTokenizer
        // Stops the grammar treats as text must not appear in a completion.
        let excluded = stopTokenIDs(tokenizer: tokenizer, configuration: context.configuration)
            .subtracting(constraint.stopTokenIDs)
            .filter { $0 >= 0 && $0 < grammarTokenizer.vocabSize }.sorted().map(Int32.init)
        var proposer = CompletionProposer(excluded: excluded) { id in
            // A special token's text disappears when special tokens are skipped.
            tokenizer.decode(tokenIds: [Int(id)], skipSpecialTokens: true).isEmpty
                && !tokenizer.decode(tokenIds: [Int(id)], skipSpecialTokens: false).isEmpty
        }
        guard
            let start = try proposer.propose(
                at: JSONLexicalTracker(), constraint: constraint, tokenizer: grammarTokenizer,
                remainingTokens: maxTokens)
        else { return (.noCompletion, nil, nil) }
        guard start.tokens.count <= maxTokens else {
            return (.budgetBelowMinimum, start.tokens.count, nil)
        }
        return (.active, start.tokens.count, BudgetGuard(start: start, proposer: proposer))
    }

    /// Whether a run with the closing zones left a complete output. At the
    /// cap it asks the matcher, after dropping the fast-forward tokens the cap
    /// kept out of the output.
    private static func zonesOutputIsComplete(
        _ outcome: Outcome, constraint: GrammarConstraint, maxTokens: Int
    ) throws -> Bool {
        if outcome.grammarStopped { return true }
        guard outcome.tokenCount >= maxTokens, !outcome.consumerStopped else { return false }
        if outcome.unemittedFastForwardCount > 0 {
            try constraint.rollback(Int32(outcome.unemittedFastForwardCount))
        }
        return try constraint.canStop()
    }

    /// How `core` samples near the budget.
    enum Policy {
        /// The closing zones: a soft bias toward closing tokens `completionReserve`
        /// tokens before the cap, a hard one `hardReserve` tokens before.
        case legacy(completionReserve: Int, hardReserve: Int, closingBias: MLXArray?)
        /// The budget guard, armed.
        case guarded(BudgetGuard)
    }

    /// How a `core` run ended.
    private struct Outcome {
        var tokenCount: Int
        var grammarStopped: Bool
        var consumerStopped: Bool
        /// Fast-forward tokens the grammar accepted but the cap kept out of the output.
        var unemittedFastForwardCount: Int
        var closure: GuidedBudgetClosure?
    }

    /// Why `core` sends a token to the output.
    private enum EmittedToken {
        case sampled, fastForward
        /// A held step of the guarded loop, recorded when it was accepted.
        case held
        /// A closing token of the guarded loop.
        case forced
    }

    /// The loop behind `run`: prefill, sampling, fast-forward and output.
    /// It does not decide whether the output is complete at the cap.
    private static func core(
        input: LMInput,
        context: ModelContext,
        constraint: GrammarConstraint,
        maxTokens: Int,
        vocabSize: Int,
        kvCache: KVCacheConfiguration?,
        kvBits: Int?,
        kvGroupSize: Int,
        quantizedKVStart: Int,
        policy: Policy,
        whitespaceBias: MLXArray?,
        whitespaceTokenIDs: Set<Int>,
        diagnosticLog: Bool,
        logitProcessor: (any LogitProcessor)?,
        logitSampler: (any LogitSampler)?,
        prefill: PrefillParameters,
        emit: (String) -> Bool
    ) throws -> Outcome {
        var completionReserve = 0
        var hardReserve = 0
        var closingBias: MLXArray?
        var budgetGuard: BudgetGuard?
        switch policy {
        case .legacy(let reserve, let hard, let bias):
            completionReserve = reserve
            hardReserve = hard
            closingBias = bias
        case .guarded(let guarded):
            budgetGuard = guarded
        }

        let model = context.model
        let diagnosticSink = GuidedGenerationDiagnosticSink.current
        let generationParameters = GenerateParameters(
            kvCache: kvCache,
            kvBits: kvBits,
            kvGroupSize: kvGroupSize,
            quantizedKVStart: quantizedKVStart)
        let kvCachePlan = try generationParameters.kvCachePlan()
        let cacheStorage = try kvCachePlan.validated(
            KVCacheStorage(
                try model.newCache(parameters: generationParameters), plan: kvCachePlan))
        var modelState: LMOutput.State?
        var processor = logitProcessor
        processor?.prompt(input.text.tokens)
        defer { processor?.finalizeGeneration() }

        let stopTokenIDs = Self.stopTokenIDs(
            tokenizer: context.tokenizer,
            configuration: context.configuration
        )

        // A stop id the grammar does not know is text to it, so the output
        // can end early on it.
        let undeclaredStopTokenIDs = stopTokenIDs.subtracting(constraint.stopTokenIDs)
            .filter { $0 >= 0 && $0 < vocabSize }.sorted()
        if !undeclaredStopTokenIDs.isEmpty {
            logger.warning(
                "Guided generation stops on token ids \(undeclaredStopTokenIDs) that the grammar treats as text. Pass them as stopTokenIds when you create the GrammarTokenizer."
            )
        }

        // Prefill prompt and get first set of logits
        var logits: MLXArray
        let inputLength = input.text.cacheSequenceLength
        switch try model.prepare(
            input, cache: cacheStorage.cache, state: nil, prefill: prefill)
        {
        case .tokens(let tokens):
            let remainingLength = tokens.cacheSequenceLength
            precondition(
                remainingLength <= inputLength,
                "LanguageModel.prepare returned more tokens than it received")
            cacheStorage.commitProcessedTokens(inputLength - remainingLength)
            let result = model(
                tokens[text: .newAxis], cache: cacheStorage.cache, state: nil)
            cacheStorage.commitProcessedTokens(remainingLength)
            modelState = result.state
            logits = result.logits

        case .logits(let result):
            cacheStorage.commitProcessedTokens(inputLength)
            modelState = result.state
            logits = result.logits
        }

        try kvCachePlan.applyAndValidate(to: cacheStorage)

        var detokenizer = context.tokenizer.makeStreamingDetokenizer()
        var tokenCount = 0
        var grammarStopped = false
        var consumerStopped = false
        // Fast-forward tokens the grammar accepted but the cap kept out of the output.
        var unemittedFastForwardCount = 0
        var whitespaceTracker = WhitespaceRunTracker(whitespaceTokenIDs: whitespaceTokenIDs)

        // Pre-compute bias arrays used in the zone policy.
        //
        // eosPenalty: -10000 at each EOS/stop position. Used in the normal
        // zone to prevent premature EOS at structurally incomplete states,
        // and in the hard zone alongside closing token penalties.
        //
        // The EOS penalty is NOT applied in the soft zone. The grammar mask
        // ensures structural validity (EOS only appears when JSON is
        // structurally complete). Removing the penalty lets the model stop
        // when output is structurally valid but semantically short, which
        // is acceptable near the budget limit.
        let eosPenalty: MLXArray? =
            if let bias = closingBias {
                {
                    let biasLen = bias.shape[0]
                    var penalty = [Float32](repeating: 0.0, count: biasLen)
                    for eos in stopTokenIDs where eos >= 0 && eos < biasLen {
                        penalty[eos] = -10000.0
                    }
                    return MLXArray(penalty)
                }()
            } else {
                nil
            }

        let clock = ContinuousClock()
        let startInstant = clock.now
        var accumulatedText = ""

        // Logit dimension is constant across the generation; capture once so the
        // grammar-mask array can be built outside applyMaskAndSample.
        let logitDim = logits.shape[logits.ndim - 1]

        // Pre-compute the first mask + its sample array (no overlap possible for
        // the first iteration). Subsequent arrays are built in the overlap window.
        var mask = try constraint.computeMask()
        var maskArray =
            budgetGuard == nil
            ? buildMaskArray(for: mask, vocabSize: vocabSize, logitDim: logitDim) : nil
        var closure: GuidedBudgetClosure?

        /// Sends `ids` to the output; false when the consumer stops.
        func emitTokens(_ ids: [Int], as kind: EmittedToken) -> Bool {
            for id in ids {
                switch kind {
                case .sampled:
                    diagnosticSink?.recordSampledToken(id)
                case .fastForward:
                    processor?.didSample(token: MLXArray([Int32(id)]))
                    diagnosticSink?.recordFastForwardToken(id)
                case .held:
                    break
                case .forced:
                    processor?.didSample(token: MLXArray([Int32(id)]))
                }
                detokenizer.append(token: id)
                processor?.didEmit(token: id)
                if let text = detokenizer.next() {
                    accumulatedText += text
                    if !emit(text) { return false }
                }
                tokenCount += 1
            }
            return true
        }

        /// Feeds `tokens` to the model, then runs `overlap` on the CPU while
        /// the GPU computes the logits after the last one.
        func feed(_ tokens: [Int32], overlap: () throws -> Void) throws {
            // One token per pass. Batching (T_q > 1 with populated cache) triggers
            // an MLX bug: scaledDotProductAttention in .causal mode creates a
            // mask of shape (T_q, T_q) instead of (T_q, T_kv), causing a
            // broadcast failure on models with global attention layers
            // (e.g., Gemma 3). Single-token passes (T_q=1) use the optimized
            // Metal kernel and skip the mask entirely.
            for (i, token) in tokens.enumerated() {
                let tokenInput = LMInput.Text(tokens: MLXArray([token]))
                let result = model(
                    tokenInput[text: .newAxis],
                    cache: cacheStorage.cache.isEmpty ? nil : cacheStorage.cache,
                    state: modelState
                )
                cacheStorage.commitProcessedTokens(tokenInput.cacheSequenceLength)
                modelState = result.state
                if i == tokens.count - 1 {
                    logits = result.logits
                }
            }

            // Quantize the KV cache after the forward pass(es), matching the
            // unconstrained TokenIterator. No-op unless `kvBits` is set.
            kvCachePlan.apply(to: cacheStorage)

            // Kick off GPU computation asynchronously
            asyncEval(logits)

            try overlap()

            // Wait for GPU to finish (may already be done)
            eval(logits)
        }

        if var budget = budgetGuard {
            // The guarded loop. Every rollback of an accepted step ends the
            // generation: some models keep a state that does not rewind.
            let grammarTokenizer = constraint.grammarTokenizer
            let declaredStops = constraint.stopTokenIDs
            let textStops = stopTokenIDs.subtracting(declaredStops)
                .filter { $0 >= 0 && $0 < vocabSize }.sorted()
            var allowed = AllowedTokens(
                mask: mask, vocabSize: vocabSize, logitDim: logitDim, textStops: textStops,
                declaredStops: declaredStops)

            func bytes(of ids: [Int]) -> [UInt8] {
                ids.flatMap { grammarTokenizer.decodedBytes(of: Int32($0)) ?? [] }
            }

            /// Emits the held steps `checkpoint` covers and makes it the firm one.
            func promote(_ checkpoint: BudgetGuard.Checkpoint) -> Bool {
                let steps = budget.held.prefix(checkpoint.coveredSteps)
                budget.held.removeFirst(checkpoint.coveredSteps)
                budget.firm = checkpoint
                budget.firm.coveredSteps = 0
                for step in steps {
                    if !emitTokens(step.tokenIDs, as: .held) { return false }
                }
                return true
            }

            /// The model ended the output: emit every held step.
            func endNaturally() {
                grammarStopped = true
                for step in budget.held {
                    if !emitTokens(step.tokenIDs, as: .held) {
                        consumerStopped = true
                        return
                    }
                }
            }

            /// Drops the held steps after the target checkpoint and writes its
            /// completion. The model is never called again.
            func force(_ reason: GuidedBudgetClosure.Reason, extra: [UInt8]) throws {
                let (target, isSoft) = budget.target(extra: extra)
                let wanted = budget.wanted(after: target, extra: extra)
                let discarded = budget.held[target.coveredSteps...].reduce(0) {
                    $0 + $1.tokenIDs.count
                }
                if discarded > 0 { try constraint.rollback(Int32(discarded)) }
                if isSoft, !promote(target) {
                    consumerStopped = true
                    return
                }

                // The same bytes the walk accepted from this state, so they cannot fail.
                var closed = false
                do {
                    try constraint.acceptBytes(target.bytes)
                    closed = try constraint.commitToken(Int32(declaredStops[0])).isTerminated
                } catch {
                    throw GrammarError.commitFailed(
                        "budget guard: verified completion rejected: \(error)")
                }
                guard closed else {
                    throw GrammarError.commitFailed("budget guard: verified completion rejected")
                }

                if !emitTokens(target.tokens.map(Int.init), as: .forced) {
                    consumerStopped = true
                    return
                }
                let (cut, path) = BudgetGuard.classify(
                    target.tracker, wanted: wanted, completion: target.bytes)
                closure = GuidedBudgetClosure(
                    cut: cut, reason: reason, path: path,
                    synthesizedPaths: BudgetGuard.synthesizedPaths(
                        from: target.tracker, completion: target.bytes),
                    forcedTokenCount: target.tokens.count, discardedTokenCount: discarded)
                grammarStopped = true
                if diagnosticLog {
                    logger.info(
                        "[GuidedGen] Budget guard closed the output: \(reason.rawValue), cut \(cut.rawValue) at \(path)"
                    )
                }
            }

            while true {
                try Task.checkCancellation()

                // An empty mask is an invalid sample too.
                guard allowed.any else {
                    try force(.invalidSample, extra: [])
                    break
                }
                let whitespace =
                    mask.needsApply && whitespaceTracker.isActive ? whitespaceBias : nil
                let token = sampleAllowed(
                    logits: logits, allowed: allowed.array, bias: whitespace,
                    logitProcessor: processor, logitSampler: logitSampler)
                let isAllowed = allowed.contains(token)

                if budget.count >= maxTokens {
                    if isAllowed && stopTokenIDs.contains(token) {
                        processor?.didSample(token: MLXArray([Int32(token)]))
                        endNaturally()
                    } else {
                        try force(.budget, extra: bytes(of: [token]))
                    }
                    break
                }
                guard isAllowed else {
                    try force(.invalidSample, extra: [])
                    break
                }
                if stopTokenIDs.contains(token) {
                    processor?.didSample(token: MLXArray([Int32(token)]))
                    endNaturally()
                    break
                }

                let result = try constraint.commitToken(Int32(token))
                let step = [token] + result.tokens.map(Int.init)
                let stepBytes = bytes(of: step)
                if !result.isTerminated && budget.count + step.count > maxTokens {
                    // The step never reaches the model.
                    try constraint.rollback(Int32(step.count))
                    try force(.budget, extra: stepBytes)
                    break
                }

                for (index, id) in step.enumerated() {
                    processor?.didSample(token: MLXArray([Int32(id)]))
                    if index == 0 {
                        diagnosticSink?.recordSampledToken(id)
                    } else {
                        diagnosticSink?.recordFastForwardToken(id)
                    }
                }
                if whitespaceBias != nil {
                    _ = whitespaceTracker.record(tokenID: token)
                }
                let events = budget.tracker.consume(stepBytes)
                budget.proposer.record(stepBytes: stepBytes)
                budget.held.append(BudgetGuard.Step(tokenIDs: step, bytes: stepBytes))
                budget.count += step.count

                if result.isTerminated {
                    // A grammar stop that the loop does not stop on.
                    endNaturally()
                    break
                }

                var mustForce = false
                try feed(step.map(Int32.init)) {
                    if events.firstByteClosedScalar, let soft = budget.soft, !promote(soft) {
                        consumerStopped = true
                        return
                    }
                    budget.soft = nil
                    let cleanliness = budget.tracker.cleanliness
                    if cleanliness != .none,
                        let proposal = try budget.proposer.propose(
                            at: budget.tracker, constraint: constraint,
                            tokenizer: grammarTokenizer,
                            remainingTokens: maxTokens - budget.count)
                    {
                        guard budget.count + proposal.tokens.count <= maxTokens else {
                            mustForce = true
                            return
                        }
                        let checkpoint = BudgetGuard.Checkpoint(
                            tracker: budget.tracker, count: budget.count, bytes: proposal.bytes,
                            tokens: proposal.tokens, coveredSteps: budget.held.count)
                        if cleanliness == .soft {
                            budget.soft = checkpoint
                        } else if !promote(checkpoint) {
                            consumerStopped = true
                            return
                        }
                    }
                    mask = try constraint.computeMask()
                    allowed = AllowedTokens(
                        mask: mask, vocabSize: vocabSize, logitDim: logitDim,
                        textStops: textStops, declaredStops: declaredStops)
                }
                if consumerStopped { break }
                if mustForce {
                    try force(.budget, extra: [])
                    break
                }
            }
        }

        // The closing zones' loop; with the guard, the loop above ran instead.
        while budgetGuard == nil, tokenCount < maxTokens {
            // Cooperative cancellation: exit promptly when the enclosing Task
            // is cancelled (e.g. test timeout or user-initiated cancellation).
            try Task.checkCancellation()

            // Diagnostic: capture mask state before sampling
            if diagnosticLog {
                let snapshot = mask.mask.withUnsafeBufferPointer { buffer -> MaskSnapshot in
                    let ptr: UnsafePointer<UInt32>? =
                        mask.needsApply
                        ? UnsafeRawPointer(buffer.baseAddress!).assumingMemoryBound(
                            to: UInt32.self)
                        : nil
                    return MaskSnapshot.capture(
                        sampleMask: ptr,
                        vocabSize: vocabSize,
                        tokenIndex: tokenCount,
                        isStop: mask.isTerminated
                    )
                }
                logger.info("\(snapshot.summary())")
            }

            // Check stop from the pre-computed mask
            if mask.isTerminated {
                if diagnosticLog {
                    logger.info(
                        "[GuidedGen] Stop reason: mask.isTerminated at token \(tokenCount)")
                }
                grammarStopped = true
                break
            }

            // Every mask we sample from passes here. Never sample from an empty
            // one; ids past the logit row cannot be sampled, as in `bitmaskToMLXArray`.
            if mask.needsApply
                && !maskAllowsAnyToken(mask, vocabSize: min(vocabSize, logitDim))
            {
                throw GuidedGenerationError.noAllowedToken(stopTokenIds: constraint.stopTokenIDs)
            }

            // Zone policy for budget management:
            //
            //   Normal zone (tokenCount < maxTokens - completionReserve):
            //     No bias. The grammar mask already gates EOS on
            //     structural validity, so primitive schemas (e.g.
            //     `{"type": "integer"}`, where the grammar allows EOS
            //     after one digit) can stop naturally after one token,
            //     without a bias layer on top.
            //
            //   Soft zone (completionReserve .. hardReserve tokens left):
            //     Closing bias only (+200 EOS, +100 closing tokens). No EOS
            //     penalty. The grammar mask ensures EOS only appears when JSON
            //     is structurally valid, so removing the penalty lets the model
            //     stop naturally. May produce shorter output for unbounded
            //     schemas, which is acceptable this close to the budget.
            //
            //   Hard zone (hardReserve tokens left):
            //     Penalize all non-closing tokens (-10000) AND EOS (-10000).
            //     Forces the model to select closing tokens (}, ], ", digits)
            //     that build up JSON structure. The grammar reaches a natural
            //     stop state when JSON is complete. EOS is penalized because
            //     the grammar may allow it at intermediate valid states before
            //     all required fields are present.
            //
            // Only applied when the grammar's mask carries exclusions
            // (`needsApply == true`). When false, the grammar is in an
            // unconditional splice (all tokens forced by FF). Applying
            // bias without a grammar mask can cause EOS selection before
            // the grammar has accepted the output.
            var activeBias: MLXArray? = nil
            if mask.needsApply {
                if let bias = closingBias {
                    if hardReserve > 0 && tokenCount >= maxTokens - hardReserve {
                        // Hard zone: force closing tokens, suppress everything else.
                        var hardBias = which(bias .> 0, Float32(0.0), Float32(-10000.0))
                        if let eosPenalty {
                            hardBias = hardBias + eosPenalty
                        }
                        activeBias = hardBias
                    } else if tokenCount >= maxTokens - completionReserve {
                        // Soft zone: nudge toward closing tokens, no EOS penalty.
                        activeBias = bias
                    }
                    // Normal zone: no bias. Grammar mask + natural EOS handle
                    // termination. Intentionally leaves `activeBias == nil`.
                }
                if let wsBias = whitespaceBias, whitespaceTracker.isActive {
                    activeBias = activeBias.map { $0 + wsBias } ?? wsBias
                }
            }
            let token = applyMaskAndSample(
                logits: logits,
                maskArray: maskArray,
                closingBias: activeBias,
                logitProcessor: processor,
                logitSampler: logitSampler
            )
            let tokenId = Int(token)

            // A caller's sampler must not pick a token the grammar excludes.
            if mask.needsApply && !maskAllows(mask, tokenId: tokenId, vocabSize: vocabSize) {
                throw GrammarError.commitFailed(
                    "the sampler chose token \(tokenId), which the grammar does not allow")
            }
            processor?.didSample(token: MLXArray([Int32(tokenId)]))

            // Track the sampled token for whitespace run detection.
            // Fast-forward tokens are NOT tracked (they are grammar-forced).
            if whitespaceBias != nil {
                _ = whitespaceTracker.record(tokenID: tokenId)
            }

            // Check EOS only when the grammar exposed a real mask
            // (`needsApply == true`). When `false` the grammar is in an
            // unconditional splice: the sampled value is irrelevant
            // because commitToken will surface the forced tokens.
            // Checking for EOS here would cause a spurious stop -- the
            // model's raw logits might have EOS as the highest value
            // even though the grammar has NOT accepted the output.
            //
            // When `needsApply` IS true: if the grammar mask allowed
            // EOS (bit = 1), the grammar considers the output
            // acceptable. If the mask did NOT allow EOS,
            // `applyMaskAndSample` set it to -inf, so the sampler could not
            // have selected it.
            if mask.needsApply {
                if stopTokenIDs.contains(tokenId) {
                    if diagnosticLog {
                        logger.info(
                            "[GuidedGen] Stop reason: EOS/unk tokenId=\(tokenId) at token \(tokenCount)"
                        )
                    }
                    grammarStopped = true
                    break
                }
            }

            // Commit to grammar
            let commitResult = try constraint.commitToken(Int32(token))

            // Yield the sampled token
            if !emitTokens([tokenId], as: .sampled) {
                consumerStopped = true
                break
            }

            if diagnosticLog {
                // Periodic progress logging (once per main loop iteration, not per FF token)
                if tokenCount % 50 == 0 {
                    let elapsed = clock.now - startInstant
                    let ms =
                        elapsed.components.seconds * 1000 + elapsed.components.attoseconds
                        / 1_000_000_000_000_000
                    let prefix = String(accumulatedText.prefix(200))
                    logger.info("[GuidedGen] token=\(tokenCount) elapsed=\(ms)ms text=\(prefix)")
                }
            }

            if commitResult.isTerminated {
                if diagnosticLog {
                    logger.info(
                        "[GuidedGen] Stop reason: commitResult.isTerminated at token \(tokenCount)"
                    )
                }
                grammarStopped = true
                break
            }

            // Handle fast-forward tokens. CommitResult.tokens carries
            // ONLY the jump-forward ids (the sampled token is not echoed
            // back by xgrammar), so use the array directly.
            let ffTokens: [Int32] = commitResult.tokens
            let emittedFF = ffTokens.prefix(max(maxTokens - tokenCount, 0))
            if !emitTokens(emittedFF.map(Int.init), as: .fastForward) {
                consumerStopped = true
                break
            }
            if emittedFF.count < ffTokens.count {
                unemittedFastForwardCount = ffTokens.count - emittedFF.count
                break
            }

            // Feed the sampled token before its FF tokens, so later logits
            // condition on the same tokens as the output. Overlap: compute the
            // next mask AND build its sample array on the CPU while the GPU
            // runs the forward pass.
            try feed([Int32(tokenId)] + ffTokens) {
                mask = try constraint.computeMask()
                maskArray = buildMaskArray(for: mask, vocabSize: vocabSize, logitDim: logitDim)
            }
        }

        if !consumerStopped, let text = detokenizer.finish(), !text.isEmpty {
            accumulatedText += text
            _ = emit(text)
        }

        if diagnosticLog {
            // Log final generation stats
            let totalElapsed = clock.now - startInstant
            let totalMs =
                totalElapsed.components.seconds * 1000 + totalElapsed.components.attoseconds
                / 1_000_000_000_000_000
            logger.info("[GuidedGen] done tokens=\(tokenCount) elapsed=\(totalMs)ms")
        }
        // Flush any xgrammar warnings (limit exceedances, parser state)
        if diagnosticLog, let logs = constraint.flushLogs() {
            logger.warning("[GuidedGen] xgrammar logs:\n\(logs)")
        }

        diagnosticSink?.recordTermination(
            grammarTerminated: grammarStopped, generatedTokenCount: tokenCount)

        return Outcome(
            tokenCount: tokenCount, grammarStopped: grammarStopped,
            consumerStopped: consumerStopped,
            unemittedFastForwardCount: unemittedFastForwardCount, closure: closure)
    }

    /// The ids the guarded loop may sample: a selection row and its host copy.
    struct AllowedTokens {
        let array: MLXArray
        let host: [Bool]
        let any: Bool

        /// The mask's ids below `vocabSize`. A stop the grammar treats as text
        /// is allowed only where a declared stop is, that is where the output can end.
        init(
            mask: MaskResult, vocabSize: Int, logitDim: Int, textStops: [Int],
            declaredStops: [Int]
        ) {
            let readCount = min(vocabSize, logitDim)
            var host = [Bool](repeating: false, count: logitDim)
            for id in 0 ..< readCount {
                host[id] =
                    !mask.needsApply
                    || (UInt32(bitPattern: mask.mask[id / 32]) >> UInt32(id % 32)) & 1 == 1
            }
            let canEnd = declaredStops.contains {
                GuidedGenerationLoop.maskAllows(mask, tokenId: $0, vocabSize: vocabSize)
            }
            if !canEnd {
                for id in textStops where id < logitDim { host[id] = false }
            }
            self.host = host
            self.any = host.contains(true)
            self.array = MLXArray(host)
        }

        func contains(_ id: Int) -> Bool { id >= 0 && id < host.count && host[id] }
    }

    /// Samples from `allowed` only: other ids are set to -inf by selection, so a
    /// NaN or infinite logit outside the mask cannot win.
    static func sampleAllowed(
        logits rawLogits: MLXArray, allowed: MLXArray, bias: MLXArray?,
        logitProcessor: (any LogitProcessor)?, logitSampler: (any LogitSampler)?
    ) -> Int {
        var logits = rawLogits[0..., -1, 0...]
        logits = logitProcessor?.process(logits: logits) ?? logits
        if let bias {
            logits = adding(bias, to: logits)
        }
        logits = which(allowed, logits, -Float.infinity)
        let sampled = logitSampler?.sample(logits: logits) ?? argMax(logits, axis: -1)
        return Int(sampled.item(UInt32.self))
    }

    /// `logits + bias`, with `bias` padded with zeros or cut to the logit width.
    static func adding(_ bias: MLXArray, to logits: MLXArray) -> MLXArray {
        let logitDim = logits.shape[logits.ndim - 1]
        let biasDim = bias.shape[0]
        if biasDim < logitDim {
            // Model logit dimension can exceed tokenizer vocab (padding/special tokens).
            // Pad with zeros so the bias has no effect on extra positions.
            return logits + concatenated([bias, MLXArray.zeros([logitDim - biasDim])])
        } else if biasDim > logitDim {
            // Tokenizer vocab can exceed model logit dimension (added special tokens
            // beyond the embedding size). Truncate to match.
            return logits + bias[0 ..< logitDim]
        }
        return logits + bias
    }

    // MARK: - Internal (visible for testing)

    /// Build the set of token ids that terminate generation.
    ///
    /// Pulls from three sources, all carried by the `ModelConfiguration` and
    /// tokenizer (all required for chat-tuned models to stop correctly):
    ///
    /// 1. `configuration.eosTokenIds` — loaded from `config.json` /
    ///    `generation_config.json` at model-load time. Chat models like
    ///    Gemma 3 ship `eos_token_id` as an array (e.g. `[1, 106]` for
    ///    `<eos>` + `<end_of_turn>`); this source is the only way to pick
    ///    up the turn-ender when the tokenizer's primary EOS is the
    ///    completion EOS.
    /// 2. `tokenizer.eosTokenId` — the tokenizer's single primary EOS.
    /// 3. `configuration.extraEOSTokens` — hardcoded-by-token-string
    ///    additions from registry entries (e.g. `["<end_of_turn>"]` on
    ///    some Gemma variants in `LLMModelFactory`). Callers needing extra
    ///    stop tokens add them here (via the model configuration), not as a
    ///    per-call argument.
    static func buildStopTokenIDs(
        tokenizer: any Tokenizer,
        configuration: ModelConfiguration
    ) -> Set<Int> {
        var stopTokenIDs = Set(configuration.eosTokenIds)
        if let eos = tokenizer.eosTokenId {
            stopTokenIDs.insert(eos)
        }
        for token in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) {
                stopTokenIDs.insert(id)
            }
        }
        return stopTokenIDs
    }

    /// The token ids a guided run stops on: `buildStopTokenIDs(tokenizer:configuration:)`
    /// plus the tokenizer's unknown token.
    ///
    /// Pass the same ids to the grammar as `stopTokenIds` when you create the
    /// `GrammarTokenizer`, so the grammar allows them only where the output can end.
    package static func stopTokenIDs(
        tokenizer: any Tokenizer,
        configuration: ModelConfiguration
    ) -> Set<Int> {
        var stopTokenIDs = buildStopTokenIDs(tokenizer: tokenizer, configuration: configuration)
        if let unknown = tokenizer.unknownTokenId {
            stopTokenIDs.insert(unknown)
        }
        return stopTokenIDs
    }

    /// Apply a *prebuilt* grammar mask and optional bias to logits, then argmax.
    ///
    /// The mask is built once per token in the eval loop's overlap window (see
    /// `buildMaskArray`) and passed in here, so this runs no `bitmaskToMLXArray`
    /// work on the sampling critical path.
    ///
    /// - Parameters:
    ///   - logits: Raw model output logits (shape: [batch, seq, vocab]).
    ///   - maskArray: Prebuilt additive grammar mask (length == logit dim;
    ///     0.0 allowed, -inf disallowed), or nil when the grammar forces all
    ///     tokens (no mask to apply).
    ///   - closingBias: Optional logit bias favoring closing tokens. Applied
    ///     after the grammar mask so masked-out tokens remain at -inf.
    ///   - logitProcessor: Optional processor, applied before the grammar mask.
    ///   - logitSampler: Sampler for the masked logits. Nil samples greedily.
    /// - Returns: The sampled token ID.
    static func applyMaskAndSample(
        logits rawLogits: MLXArray,
        maskArray: MLXArray?,
        closingBias: MLXArray? = nil,
        logitProcessor: (any LogitProcessor)? = nil,
        logitSampler: (any LogitSampler)? = nil
    ) -> UInt32 {
        // Extract last-position logits: [batch, seq, vocab] -> [vocab]
        var logits = rawLogits[0..., -1, 0...]
        logits = logitProcessor?.process(logits: logits) ?? logits

        if let maskArray {
            logits = logits + maskArray
        }

        if let bias = closingBias {
            logits = adding(bias, to: logits)
        }

        let sampled = logitSampler?.sample(logits: logits) ?? argMax(logits, axis: -1)
        return sampled.item(UInt32.self)
    }

    /// Whether `mask` allows `tokenId`. Ids at or beyond `vocabSize` are never
    /// allowed, matching `bitmaskToMLXArray`.
    static func maskAllows(_ mask: MaskResult, tokenId: Int, vocabSize: Int) -> Bool {
        guard tokenId >= 0, tokenId < vocabSize, tokenId / 32 < mask.mask.count else {
            return false
        }
        return (UInt32(bitPattern: mask.mask[tokenId / 32]) >> UInt32(tokenId % 32)) & 1 == 1
    }

    /// Whether `mask` allows at least one id below `vocabSize`. Bits at or
    /// beyond `vocabSize` in the last word do not count.
    static func maskAllowsAnyToken(_ mask: MaskResult, vocabSize: Int) -> Bool {
        let fullWords = min(max(vocabSize, 0) / 32, mask.mask.count)
        if mask.mask[..<fullWords].contains(where: { $0 != 0 }) {
            return true
        }
        let tailBits = vocabSize % 32
        guard tailBits > 0, fullWords < mask.mask.count else { return false }
        let tailMask = (UInt32(1) << UInt32(tailBits)) - 1
        return UInt32(bitPattern: mask.mask[fullWords]) & tailMask != 0
    }

    /// Build the additive grammar-mask array for a freshly computed `MaskResult`,
    /// or nil when the grammar needs no mask applied (unconditional FF splice).
    ///
    /// Hoisted out of `applyMaskAndSample` so the loop can build it in the
    /// CPU/GPU overlap window (alongside `computeMask`) instead of on the
    /// critical path at sample time. `logitDim` is the model's logit dimension
    /// (constant across the generation); `vocabSize` is the grammar bitmask's
    /// valid-bit count.
    static func buildMaskArray(for mask: MaskResult, vocabSize: Int, logitDim: Int) -> MLXArray? {
        guard mask.needsApply else { return nil }
        return mask.mask.withUnsafeBufferPointer { buffer in
            let ptr = UnsafeRawPointer(buffer.baseAddress!).assumingMemoryBound(to: UInt32.self)
            return bitmaskToMLXArray(ptr, maskBitCount: vocabSize, totalCount: logitDim)
        }
    }

    /// Convert a packed bitmask (1 bit per token) to an MLXArray of floats.
    /// Allowed tokens get 0.0, disallowed tokens get -inf.
    ///
    /// `maskBitCount` is the number of valid bits in the mask (= tokenizer vocab
    /// size). `totalCount` is the model's logit dimension. When the tokenizer
    /// has more tokens than the model has logits (e.g. added special tokens
    /// beyond the embedding dimension), we only read `min(maskBitCount, totalCount)`
    /// bits. Positions beyond the mask are left at -inf.
    ///
    /// Internal (not private) so the mask-build microbenchmark can time it in
    /// isolation.
    static func bitmaskToMLXArray(
        _ maskPtr: UnsafePointer<UInt32>,
        maskBitCount: Int,
        totalCount: Int
    ) -> MLXArray {
        var floats = [Float](repeating: -Float.infinity, count: totalCount)
        let readCount = min(maskBitCount, totalCount)
        for i in 0 ..< readCount {
            let word = maskPtr[i / 32]
            let bit = (word >> (UInt32(i) % 32)) & 1
            if bit == 1 {
                floats[i] = 0.0
            }
        }
        return MLXArray(floats)
    }
}
