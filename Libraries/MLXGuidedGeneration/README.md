# MLXGuidedGeneration

Guided (constrained) generation for MLX. It forces a language model's output to conform to a JSON Schema, an EBNF grammar, or an XGrammar structural tag by masking the token logits at every decoding step, so the result is always structurally valid. It works with any MLX language model and runs on macOS 14 / iOS 17 and later.

## When to use it

Use guided generation whenever a model's output needs to be data that your code can rely on, such as the fields of a form or the arguments for a tool call.

## Usage

### Built-in with `MLXFoundationModels`

With an MLX model running through `MLXFoundationModels`, guided generation is automatic: pass a `@Generable` type to `respond`, and the response is constrained to match its schema.

```swift
import Foundation
import FoundationModels
import HuggingFace
import MLXFoundationModels
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

@available(iOS 26.0, macOS 26.0, visionOS 26.0, *)
@Generable
struct Neighborhood {
    let name: String
    let knownFor: String
}

if #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) {
    let model = #huggingFaceLanguageModel(
        configuration: LLMRegistry.gemma3_1B_qat_4bit,
        capabilities: [.guidedGeneration])
    let session = LanguageModelSession(model: model)
    let response = try await session.respond(
        to: "Suggest a Chicago neighborhood to explore.",
        generating: Neighborhood.self)
    print(response.content)  // a Neighborhood, guaranteed to match the schema
}
```

Learn more about how [`MLXFoundationModels`](../MLXFoundationModels/README.md) integrates `mlx-swift-lm` with Apple's `FoundationModels` framework.

### Standalone on any MLX model

MLXGuidedGeneration constrains any MLX model's output to a JSON Schema, just as in the `@Generable` example above. It supports macOS 14 / iOS 17 and later.

```swift
import HuggingFace
import MLXGuidedGeneration
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

// Load any MLX model yourself; here the same gemma model as above.
let container = try await #huggingFaceLoadModelContainer(
    configuration: LLMRegistry.gemma3_1B_qat_4bit)

let output = try await container.perform { context in
    let tokenizer = context.tokenizer

    // 1. Extract the vocab in the shape XGrammar expects.
    let grammarVocab = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)

    // 2. Build a grammar tokenizer. The stop tokens must match the ids the
    //    loop stops on, or the output can end early on one of them.
    let configuration = context.configuration
    let stopTokenIds =
        Array(configuration.eosTokenIds)
        + [tokenizer.eosTokenId, tokenizer.unknownTokenId].compactMap { $0 }
        + configuration.extraEOSTokens.compactMap { tokenizer.convertTokenToId($0) }
    let grammarTokenizer = try GrammarTokenizer(
        vocab: grammarVocab.vocab,
        vocabType: grammarVocab.vocabType,
        eosTokenId: Int32(tokenizer.eosTokenId ?? 0),
        stopTokenIds: stopTokenIds)

    // 3. Compile a JSON Schema into a constraint.
    let schema = #"{"type":"object","properties":{"name":{"type":"string"},"knownFor":{"type":"string"}}}"#
    let constraint = try GrammarConstraint(
        tokenizer: grammarTokenizer,
        jsonSchema: schema,
        fastForward: true,
        hostTokenizer: tokenizer)

    // 4. Run the guided loop, collecting the constrained output.
    let input = try await context.processor.prepare(
        input: UserInput(prompt: "Suggest a Chicago neighborhood to explore, as JSON."))
    var output = ""
    try GuidedGenerationLoop.run(
        input: input,
        context: context,
        constraint: constraint,
        maxTokens: 256,
        vocabSize: grammarTokenizer.vocabSize
    ) { delta in
        output += delta
        return true
    }
    return output
}
print(output)  // valid JSON matching `schema`
```

> [!WARNING]
> `GuidedGenerationLoop.run` can block for hundreds of milliseconds on a cold
> grammar compile: the first call for a given schema/grammar and tokenizer
> compiles the grammar and builds its token mask, and neither step yields. Don't
> call it from `@MainActor` — run it in `Task.detached` or on a background
> executor. Later calls that reuse the same compiled grammar and tokenizer skip
> the compile. Pre-warming the expected schema with a throwaway
> `GrammarConstraint` from a background task before the user-visible request
> removes the blocking window entirely.

### Ending within the token budget

`GuidedGenerationLoop.run` stops at `maxTokens`, and a JSON output cut there is incomplete: it throws `GuidedGenerationError.incompleteOutput`.
`GuidedGenerationLoop.generate` takes the same parameters and adds a budget guard, which ends the output as a complete sentence of the grammar within `maxTokens`.

```swift
let result = try GuidedGenerationLoop.generate(
    input: input,
    context: context,
    constraint: constraint,
    maxTokens: 256,
    vocabSize: grammarTokenizer.vocabSize
) { delta in
    output += delta
    return true
}
if let closure = result.closure {
    // The guard closed the output: `closure.cut` says what was cut, at `closure.path`.
}
```

How it works: the loop keeps ready a completion that the grammar verified from the last clean place in the output, such as after a complete value, and that fits in the tokens left.
When the model's next tokens would not leave room for it, the loop drops the tokens after that place and writes the completion instead of sampling.

With the guard armed (`result.guardStatus == .active`), for any model, any logits (NaN and infinities included) and any sampler, unless the task is cancelled, `emit` returns false, or the model or the grammar throws:

- `generate` returns normally and emits at most `maxTokens` tokens;
- the output is a complete sentence of the grammar;
- `result.closure` is nil only when the model itself ended a complete output;
- the loop writes only bytes the grammar forces and printable ASCII bytes without `\`, and for JSON it starts from a clean place: never inside an escape, a partial character, a key, or a number the model could still make longer.

The guarantee assumes that xgrammar's rollback restores the matcher exactly.
That does not hold for grammars with token budget rules (`max_tokens` in EBNF or in structural tags): the guarantee does not cover them.
JSON schemas never produce such rules.

The guard does not arm when the grammar knows no stop token, when no completion is found at the start, or when the shortest one needs more than `maxTokens`.
Then `generate` runs as `run` does, with the closing zones of `legacyZones`, and `result.guardStatus` says why.
It never throws `incompleteOutput`: it returns `result.isComplete == false`.

Limits:

- Inside a string with `enum`, `format`, `pattern` or `minLength` there is a checkpoint only when the grammar lets the string close or forces all the rest of it.
  Otherwise, if the budget ends there, what the model had written in that string is discarded, and the guard writes the value.
- A value the guard writes is the shortest it finds, not what the model meant: an empty string, the number `0`, the boolean `false`, the first `enum` value it reaches.
  `closure.synthesizedPaths` lists these values.
- A text cut by the budget stays cut: `closure.cut == .string` and `closure.path` tell where.
- With `format` and `pattern` the first completion can be long (about 300 bytes for an email), so with a small budget the guard may not arm.

## Why it is bundled this way

The engine is backed by [XGrammar](https://github.com/mlc-ai/xgrammar), which we vendor in-repo and compile here rather than depend on the official XGrammar Swift package. Compiling it ourselves lets us rename its C++ namespace so our copy cannot collide with any other XGrammar linked into the same binary. Anyone else who depends on XGrammar can link their own copy alongside ours, each working independently.

The C++ only compiles when you link `MLXGuidedGeneration` — directly, or through `MLXFoundationModels` with the `FoundationModelsIntegration` trait enabled.
