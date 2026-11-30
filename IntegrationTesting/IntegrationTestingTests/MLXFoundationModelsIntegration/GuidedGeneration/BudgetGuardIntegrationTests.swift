// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Testing
import Foundation
import MLXLMCommon
import FoundationModels
@testable import MLXFoundationModels
@testable import MLXGuidedGeneration

/// The budget guard through the adapter, with a real model.
extension ModelLoadingSuite {
    @Suite(.serialized, .timeLimit(.minutes(10))) struct BudgetGuardIntegrationTests {}
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct Essay {
    var title: String
    var summary: String
    var conclusion: String
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
@Generable
private struct CountryList {
    var countries: [String]
}

extension ModelLoadingSuite.BudgetGuardIntegrationTests {

    static let essayPrompt =
        "Write a very detailed and thorough essay about travel and exploration. Be extremely verbose and comprehensive."

    /// The budget keys arrive after all the response text.
    @Test("Adapter emits budget keys after the text")
    func adapterEmitsBudgetKeysAfterText() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: TestFixtures.defaultModelID),
            capabilities: [.guidedGeneration, .toolCalling],
            budgetGuard: true,
            weightsLocation: testWeightsLocation(modelID:),
            load: testLoad())
        let executor = try makeMLXExecutor(for: model)
        let transcript = Transcript(entries: [
            .prompt(
                Transcript.Prompt(
                    segments: [.text(Transcript.TextSegment(content: Self.essayPrompt))],
                    responseFormat: nil))
        ])
        let request = makeExecutorRequest(
            transcript: transcript,
            schema: Essay.generationSchema,
            generationOptions: GenerationOptions(maximumResponseTokens: 64)
        )

        // Keep the stream alive: its deinit cancels the response.
        let stream = try await executeResponse(executor, request: request, model: model)
        var events: [MLXLanguageModel.Executor.GenerationEvent] = []
        for try await event in stream {
            events.append(event)
        }

        var text = ""
        var lastTextIndex: Int?
        var budgetIndex: Int?
        var budgetKeys: [String: any ConvertibleToGeneratedContent & Sendable] = [:]
        var incomplete = false
        for (index, event) in events.enumerated() {
            switch event {
            case .appendText(let chunk, _, .response):
                text += chunk
                lastTextIndex = index
            case .updateMetadata(let metadata, _):
                if metadata["budgetGuard"] != nil {
                    budgetIndex = index
                    budgetKeys = metadata
                }
                if metadata["incompleteOutput"] != nil { incomplete = true }
            default:
                break
            }
        }
        print("[adapterEmitsBudgetKeysAfterText] Output: \(text.prefix(400)), keys \(budgetKeys)")

        let lastText = try #require(lastTextIndex, "The response should have text")
        let budget = try #require(budgetIndex, "The response should have the budget keys")
        #expect(budget > lastText, "The budget keys must follow all text deltas")
        #expect(budgetKeys["budgetGuard"] as? Bool == true)
        #expect(budgetKeys["budgetClosure"] is String)
        #expect(budgetKeys["budgetClosurePath"] is String)
        #expect(budgetKeys["budgetClosureSynthesized"] is String)
        #expect(budgetKeys["budgetClosureDiscarded"] is Int)
        #expect(budgetKeys["budgetClosureReason"] as? String == "budget")
        #expect(!incomplete)
        #expect(try JSONSerialization.jsonObject(with: Data(text.utf8)) is [String: Any])
    }

    /// FoundationModels keeps only the last metadata update of a response, so
    /// with the guard not armed and the output cut, that update has every key.
    @Test("Unarmed guard keeps its keys when the output stops at the limit")
    func unarmedGuardKeepsItsKeys() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: TestFixtures.defaultModelID),
            capabilities: [.guidedGeneration, .toolCalling],
            budgetGuard: true,
            weightsLocation: testWeightsLocation(modelID:),
            load: testLoad())
        let executor = try makeMLXExecutor(for: model)
        let request = makeExecutorRequest(
            transcript: Transcript(entries: [
                .prompt(
                    Transcript.Prompt(
                        segments: [.text(Transcript.TextSegment(content: Self.essayPrompt))],
                        responseFormat: nil))
            ]),
            schema: Essay.generationSchema,
            generationOptions: GenerationOptions(maximumResponseTokens: 8)
        )

        let stream = try await executeResponse(executor, request: request, model: model)
        var updates: [[String: any ConvertibleToGeneratedContent & Sendable]] = []
        for try await event in stream {
            if case .updateMetadata(let metadata, _) = event { updates.append(metadata) }
        }
        print("[unarmedGuardKeepsItsKeys] Updates: \(updates)")

        let last = try #require(updates.last, "The response should have metadata")
        #expect(updates.count <= 2, "The request keys first, then one update with the rest")
        #expect(last["budgetGuard"] as? Bool == false)
        #expect(last["budgetGuardUnavailable"] as? String == "budgetBelowMinimum")
        #expect(last["incompleteOutput"] as? Bool == true)
        #expect(last["modelID"] as? String == TestFixtures.defaultModelID)
        #expect(last["requestID"] as? String == request.id.uuidString)
    }

    /// With the guard off, the update that ends a cut output keeps the request keys.
    @Test("Guard off keeps the request keys when the output stops at the limit")
    func guardOffKeepsRequestKeys() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: TestFixtures.defaultModelID),
            capabilities: [.guidedGeneration, .toolCalling],
            budgetGuard: false,
            weightsLocation: testWeightsLocation(modelID:),
            load: testLoad())
        let executor = try makeMLXExecutor(for: model)
        let request = makeExecutorRequest(
            transcript: Transcript(entries: [
                .prompt(
                    Transcript.Prompt(
                        segments: [.text(Transcript.TextSegment(content: Self.essayPrompt))],
                        responseFormat: nil))
            ]),
            schema: Essay.generationSchema,
            generationOptions: GenerationOptions(maximumResponseTokens: 8)
        )

        let stream = try await executeResponse(executor, request: request, model: model)
        var updates: [[String: any ConvertibleToGeneratedContent & Sendable]] = []
        for try await event in stream {
            if case .updateMetadata(let metadata, _) = event { updates.append(metadata) }
        }
        print("[guardOffKeepsRequestKeys] Updates: \(updates)")

        let last = try #require(updates.last, "The response should have metadata")
        #expect(updates.count <= 2, "The request keys first, then one update with the rest")
        #expect(last["incompleteOutput"] as? Bool == true)
        #expect(last["modelID"] as? String == TestFixtures.defaultModelID)
        #expect(last["requestID"] as? String == request.id.uuidString)
    }

    /// The grammar stops a long list at `unboundedArrayItemLimit`.
    @Test("Item limit stops a long list")
    func itemLimitStopsALongList() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: TestFixtures.defaultModelID),
            capabilities: [.guidedGeneration, .toolCalling],
            unboundedArrayItemLimit: 3,
            weightsLocation: testWeightsLocation(modelID:),
            load: testLoad())
        let executor = try makeMLXExecutor(for: model)
        let request = makeExecutorRequest(
            transcript: Transcript(entries: [
                .prompt(
                    Transcript.Prompt(
                        segments: [
                            .text(
                                Transcript.TextSegment(
                                    content: "List 20 countries of the world, one per item."))
                        ],
                        responseFormat: nil))
            ]),
            schema: CountryList.generationSchema,
            generationOptions: GenerationOptions(maximumResponseTokens: 256)
        )

        let stream = try await executeResponse(executor, request: request, model: model)
        var text = ""
        var lastMetadata: [String: any ConvertibleToGeneratedContent & Sendable] = [:]
        for try await event in stream {
            switch event {
            case .appendText(let chunk, _, .response): text += chunk
            case .updateMetadata(let metadata, _): lastMetadata = metadata
            default: break
            }
        }
        print("[itemLimitStopsALongList] Output: \(text), keys \(lastMetadata)")

        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        let countries = try #require(object["countries"] as? [Any])
        #expect(!countries.isEmpty)
        #expect(countries.count <= 3)
        #expect(lastMetadata["incompleteOutput"] == nil)
        #expect(lastMetadata["budgetClosure"] == nil, "The limit ends the list, not the budget")
    }

    // MARK: - GPU Memory Cleanup

    @Test("Cleanup: release GPU resources after budget guard tests")
    func releaseGPUResources() async {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        await releaseAllGPUMemory()
    }
}

#endif
