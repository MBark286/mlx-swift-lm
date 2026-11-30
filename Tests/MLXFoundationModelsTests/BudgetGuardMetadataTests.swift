// Copyright © 2026 Apple Inc.

#if FoundationModelsIntegration && canImport(FoundationModels, _version: 2)

import Foundation
import FoundationModels
import Testing

@testable import MLXFoundationModels
@testable import MLXGuidedGeneration
import MLXLMCommon

@Suite("Budget guard metadata")
struct BudgetGuardMetadataTests {

    struct LoadFailure: Error {}

    static func result(
        status: GuidedGenerationResult.GuardStatus = .active, isComplete: Bool = true,
        closure: GuidedBudgetClosure? = nil
    ) -> GuidedGenerationResult {
        GuidedGenerationResult(
            tokenCount: 64, isComplete: isComplete, stoppedByConsumer: false,
            guardStatus: status, minimumTokens: 21, closure: closure)
    }

    static func closure(path: String = "/text", synthesized: [String]) -> GuidedBudgetClosure {
        GuidedBudgetClosure(
            cut: .string, reason: .budget, path: path, synthesizedPaths: synthesized,
            forcedTokenCount: 21, discardedTokenCount: 1)
    }

    @available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
    static func metadata(_ result: GuidedGenerationResult) -> [String: Any] {
        MLXLanguageModel.Executor.budgetMetadata(for: result).mapValues { $0 as Any }
    }

    /// The model ended the output: only `budgetGuard`.
    @Test func naturalEndHasOnlyTheFlag() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let metadata = Self.metadata(Self.result())
        #expect(Array(metadata.keys) == ["budgetGuard"])
        #expect(metadata["budgetGuard"] as? Bool == true)
    }

    /// A cut string has every closure key.
    @Test func closureHasEveryKey() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let metadata = Self.metadata(
            Self.result(closure: Self.closure(synthesized: ["/citedPassages"])))
        #expect(metadata["budgetGuard"] as? Bool == true)
        #expect(metadata["budgetGuardUnavailable"] == nil)
        #expect(metadata["budgetClosure"] as? String == "string")
        #expect(metadata["budgetClosurePath"] as? String == "/text")
        #expect(metadata["budgetClosureSynthesized"] as? String == #"["/citedPassages"]"#)
        #expect(metadata["budgetClosureDiscarded"] as? Int == 1)
        #expect(metadata["budgetClosureReason"] as? String == "budget")
        #expect(metadata["incompleteOutput"] == nil)
    }

    /// A guard that did not arm says why.
    @Test func unarmedGuardSaysWhy() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let metadata = Self.metadata(Self.result(status: .budgetBelowMinimum))
        #expect(metadata["budgetGuard"] as? Bool == false)
        #expect(metadata["budgetGuardUnavailable"] as? String == "budgetBelowMinimum")
        #expect(metadata["budgetClosure"] == nil)
    }

    /// An incomplete output from the closing zones has no closure keys.
    @Test func incompleteOutputHasNoClosure() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let metadata = Self.metadata(Self.result(status: .noCompletion, isComplete: false))
        #expect(metadata["budgetGuard"] as? Bool == false)
        #expect(metadata["budgetGuardUnavailable"] as? String == "noCompletion")
        #expect(metadata.keys.allSatisfy { !$0.hasPrefix("budgetClosure") })
    }

    /// A client keeps only the last update of a response: with the guard not
    /// armed and the output cut, it still has every key.
    @Test func closingUpdateKeepsEveryKey() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let session = LanguageModelSession(model: UnarmedReplayModel())
        _ = try await session.respond(to: "Write an essay.")

        let response = try #require(
            session.transcript.compactMap { entry -> Transcript.Response? in
                if case .response(let response) = entry { return response }
                return nil
            }.last)
        let metadata = response.metadata
        #expect(
            Set(metadata.keys)
                == [
                    "modelID", "requestID", "budgetGuard", "budgetGuardUnavailable",
                    "incompleteOutput",
                ])
        #expect(try metadata["budgetGuard"]?.value(Bool.self) == false)
        #expect(try metadata["budgetGuardUnavailable"]?.value(String.self) == "budgetBelowMinimum")
        #expect(try metadata["incompleteOutput"]?.value(Bool.self) == true)
        #expect(try metadata["modelID"]?.value(String.self) == "org/repo")
    }

    /// FoundationModels replaces a response's metadata on each update; it
    /// does not merge them. This is why the closing update repeats the request keys.
    @Test func frameworkKeepsOnlyTheLastUpdate() async throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let session = LanguageModelSession(model: TwoUpdatesModel())
        _ = try await session.respond(to: "Write a title.")

        let response = try #require(
            session.transcript.compactMap { entry -> Transcript.Response? in
                if case .response(let response) = entry { return response }
                return nil
            }.last)
        #expect(Set(response.metadata.keys) == ["second"])
        #expect(try response.metadata["second"]?.value(Bool.self) == true)
    }

    /// Pointers with `"` and `\` stay valid JSON and read back the same.
    @Test func synthesizedPathsAreValidJSON() throws {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let paths = [#"/a"b"#, #"/c\d"#, "/e~1f", ""]
        let metadata = Self.metadata(Self.result(closure: Self.closure(synthesized: paths)))
        let text = try #require(metadata["budgetClosureSynthesized"] as? String)
        let decoded = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String]
        #expect(decoded == paths)
    }

    /// The initializer stores `budgetGuard`; it is on by default.
    @Test func initializerStoresTheFlag() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let load: MLXLanguageModel.ProgressContainerLoader = { _, _ in throw LoadFailure() }
        let location: @Sendable (String) -> URL = { _ in URL(fileURLWithPath: "/tmp") }
        let configuration = ModelConfiguration(id: "org/repo")

        let byDefault = MLXLanguageModel(
            configuration: configuration, weightsLocation: location, load: load)
        let off = MLXLanguageModel(
            configuration: configuration, budgetGuard: false, weightsLocation: location,
            load: load)
        #expect(byDefault.budgetGuard)
        #expect(!off.budgetGuard)
    }

    /// The deprecated initializer turns the guard on.
    @available(*, deprecated, message: "Calls the deprecated initializer on purpose")
    @Test func deprecatedInitializerTurnsTheGuardOn() {
        guard #available(iOS 27.0, macOS 27.0, visionOS 27.0, *) else { return }
        let load: MLXLanguageModel.ContainerLoader = { _, _ in throw LoadFailure() }
        let model = MLXLanguageModel(
            configuration: ModelConfiguration(id: "org/repo"),
            weightsLocation: { _ in URL(fileURLWithPath: "/tmp") }, load: load)
        #expect(model.budgetGuard)
    }
}

/// Sends, through the adapter's emit helpers, what the adapter sends for a
/// schema response whose guard did not arm and whose output stopped at the limit.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct UnarmedReplayModel: FoundationModels.LanguageModel {
    typealias Executor = UnarmedReplayExecutor
    var capabilities: LanguageModelCapabilities { LanguageModelCapabilities([.guidedGeneration]) }
    var executorConfiguration: UnarmedReplayExecutor.Configuration { .init() }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct UnarmedReplayExecutor: LanguageModelExecutor {
    typealias Model = UnarmedReplayModel
    struct Configuration: Hashable, Sendable {}

    init(configuration: Configuration) throws {}

    nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest, model: UnarmedReplayModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        typealias Adapter = MLXLanguageModel.Executor
        let entryID = UUID().uuidString
        let requestMetadata: [String: any ConvertibleToGeneratedContent & Sendable] = [
            "modelID": "org/repo", "requestID": request.id.uuidString,
        ]
        await Adapter.emitMetadata(requestMetadata, entryID: entryID, into: channel)
        await Adapter.emit(
            text: #"{"title":"Trav"#, entryID: entryID, destination: .response, into: channel)
        let result = BudgetGuardMetadataTests.result(
            status: .budgetBelowMinimum, isComplete: false)
        await Adapter.emitClosingMetadata(
            Adapter.schemaClosingMetadata(budgetResult: result, incomplete: true),
            requestMetadata: requestMetadata, entryID: entryID, into: channel)
    }
}

/// Sends text and then two metadata updates with different keys, straight to
/// the channel, without the adapter.
@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct TwoUpdatesModel: FoundationModels.LanguageModel {
    typealias Executor = TwoUpdatesExecutor
    var capabilities: LanguageModelCapabilities { LanguageModelCapabilities([.guidedGeneration]) }
    var executorConfiguration: TwoUpdatesExecutor.Configuration { .init() }
}

@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)
private struct TwoUpdatesExecutor: LanguageModelExecutor {
    typealias Model = TwoUpdatesModel
    struct Configuration: Hashable, Sendable {}

    init(configuration: Configuration) throws {}

    nonisolated(nonsending) func respond(
        to request: LanguageModelExecutorGenerationRequest, model: TwoUpdatesModel,
        streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {
        let entryID = UUID().uuidString
        await channel.send(
            .response(entryID: entryID, action: .appendText("A title", tokenCount: 1)))
        await channel.send(.response(entryID: entryID, action: .updateMetadata(["first": true])))
        await channel.send(.response(entryID: entryID, action: .updateMetadata(["second": true])))
    }
}

#endif
