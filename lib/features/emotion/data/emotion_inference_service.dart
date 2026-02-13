import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:dart_bert_tokenizer/dart_bert_tokenizer.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

class EmotionInferenceResult {
  final List<EmotionLabelConfidence> confidences;
  final String emotion;
  final double confidence;
  final TokenizationStats tokenizationStats;
  final double inferenceMs;

  const EmotionInferenceResult({
    required this.confidences,
    required this.emotion,
    required this.confidence,
    required this.tokenizationStats,
    required this.inferenceMs,
  });
}

class EmotionLabelConfidence {
  final String label;
  final double confidence;

  const EmotionLabelConfidence({required this.label, required this.confidence});
}

class TokenizationStats {
  final int sequenceLength;
  final int nonPaddingTokenCount;
  final int maxSequenceLength;
  final bool wasTruncated;
  final double tokenizationMs;

  const TokenizationStats({
    required this.sequenceLength,
    required this.nonPaddingTokenCount,
    required this.maxSequenceLength,
    required this.wasTruncated,
    required this.tokenizationMs,
  });
}

class EmotionTokenizationResult {
  final Int32List inputIds;
  final Int32List attentionMask;
  final Int32List tokenTypeIds;
  final TokenizationStats stats;

  const EmotionTokenizationResult({
    required this.inputIds,
    required this.attentionMask,
    required this.tokenTypeIds,
    required this.stats,
  });
}

class EmotionInferenceService {
  static const String _modelAsset = 'assets/bert-emotion/bert-emotion.onnx';
  static const String _vocabAsset = 'assets/bert-emotion/vocab.txt';
  static const String _configAsset = 'assets/bert-emotion/config.json';
  static const int _defaultMaxSequenceLength = 512;

  final OnnxRuntime _runtime = OnnxRuntime();

  OrtSession? _session;
  WordPieceTokenizer? _tokenizer;
  int _maxSequenceLength = _defaultMaxSequenceLength;

  List<String> _labels = const [
    'sadness',
    'anger',
    'love',
    'surprise',
    'fear',
    'happiness',
    'neutral',
    'disgust',
    'shame',
    'guilt',
    'confusion',
    'desire',
    'sarcasm',
  ];

  bool get isReady => _session != null && _tokenizer != null;

  Future<void> load() async {
    final modelAsset = await _resolveModelAssetPath();
    final tokenizer = await _createTokenizerFromAsset();

    final configRaw = await rootBundle.loadString(_configAsset);
    final configMap = jsonDecode(configRaw) as Map<String, dynamic>;
    final maxPositionEmbeddings = configMap['max_position_embeddings'];
    if (maxPositionEmbeddings is int && maxPositionEmbeddings > 0) {
      _maxSequenceLength = maxPositionEmbeddings;
    }

    tokenizer.enableTruncation(maxLength: _maxSequenceLength);
    tokenizer.enablePadding(length: _maxSequenceLength);

    final idToLabel = configMap['id2label'] as Map<String, dynamic>?;
    if (idToLabel != null && idToLabel.isNotEmpty) {
      final parsed = idToLabel.entries.toList()
        ..sort((a, b) => int.parse(a.key).compareTo(int.parse(b.key)));
      _labels = parsed.map((entry) => entry.value.toString()).toList();
    }

    final session = await _createSessionWithFallbacks(modelAsset);

    await _session?.close();
    _session = session;
    _tokenizer = tokenizer;
  }

  Future<EmotionTokenizationResult> tokenize(String text) async {
    if (!isReady) {
      throw StateError('Model is not loaded.');
    }
    final normalizedText = text.trim();
    if (normalizedText.isEmpty) {
      throw ArgumentError('Input text cannot be empty.');
    }

    final tokenizationStopwatch = Stopwatch()..start();
    final encoding = _tokenizer!.encode(normalizedText);

    final inputIds = Int32List.fromList(
      encoding.ids.map((value) => value.toInt()).toList(),
    );
    final attentionMask = Int32List.fromList(
      encoding.attentionMask.map((value) => value.toInt()).toList(),
    );
    final tokenTypeIds = Int32List.fromList(
      encoding.typeIds.map((value) => value.toInt()).toList(),
    );
    tokenizationStopwatch.stop();

    final nonPaddingTokenCount = attentionMask
        .where((value) => value > 0)
        .length;
    final wasTruncated = nonPaddingTokenCount >= _maxSequenceLength;
    final stats = TokenizationStats(
      sequenceLength: inputIds.length,
      nonPaddingTokenCount: nonPaddingTokenCount,
      maxSequenceLength: _maxSequenceLength,
      wasTruncated: wasTruncated,
      tokenizationMs: tokenizationStopwatch.elapsedMicroseconds / 1000,
    );

    return EmotionTokenizationResult(
      inputIds: inputIds,
      attentionMask: attentionMask,
      tokenTypeIds: tokenTypeIds,
      stats: stats,
    );
  }

  Future<EmotionInferenceResult> infer(String text) async {
    final tokenized = await tokenize(text);
    return inferFromTokenization(tokenized);
  }

  Future<EmotionInferenceResult> inferFromTokenization(
    EmotionTokenizationResult tokenized,
  ) async {
    if (!isReady) {
      throw StateError('Model is not loaded.');
    }

    OrtValue? inputIdsTensor;
    OrtValue? attentionMaskTensor;
    OrtValue? tokenTypeIdsTensor;
    Map<String, OrtValue> outputs = {};

    try {
      final inferenceStopwatch = Stopwatch()..start();

      inputIdsTensor = await OrtValue.fromList(tokenized.inputIds, [
        1,
        tokenized.inputIds.length,
      ]);
      attentionMaskTensor = await OrtValue.fromList(tokenized.attentionMask, [
        1,
        tokenized.attentionMask.length,
      ]);
      tokenTypeIdsTensor = await OrtValue.fromList(tokenized.tokenTypeIds, [
        1,
        tokenized.tokenTypeIds.length,
      ]);

      final inputs = <String, OrtValue>{
        'input_ids': inputIdsTensor,
        'attention_mask': attentionMaskTensor,
        'token_type_ids': tokenTypeIdsTensor,
      };

      outputs = await _session!.run(inputs);

      final logitsTensor = outputs['logits'] ?? outputs.values.first;
      final logitsData = await logitsTensor.asFlattenedList();
      final logits = logitsData
          .map((value) => (value as num).toDouble())
          .toList();
      inferenceStopwatch.stop();

      final probabilities = _softmax(logits);
      final predictedIndex = _argmax(probabilities);
      final confidence = probabilities[predictedIndex];
      final emotion = predictedIndex < _labels.length
          ? _labels[predictedIndex]
          : 'label_$predictedIndex';

      final confidences = <EmotionLabelConfidence>[];
      for (var index = 0; index < probabilities.length; index++) {
        final label = index < _labels.length ? _labels[index] : 'label_$index';
        confidences.add(
          EmotionLabelConfidence(
            label: label,
            confidence: probabilities[index],
          ),
        );
      }
      confidences.sort((a, b) => b.confidence.compareTo(a.confidence));

      return EmotionInferenceResult(
        confidences: confidences,
        emotion: emotion,
        confidence: confidence,
        tokenizationStats: tokenized.stats,
        inferenceMs: inferenceStopwatch.elapsedMicroseconds / 1000,
      );
    } finally {
      await inputIdsTensor?.dispose();
      await attentionMaskTensor?.dispose();
      await tokenTypeIdsTensor?.dispose();
      for (final tensor in outputs.values) {
        await tensor.dispose();
      }
    }
  }

  Future<void> dispose() async {
    await _session?.close();
    _session = null;
    _tokenizer = null;
  }

  Future<WordPieceTokenizer> _createTokenizerFromAsset() async {
    final vocabContent = await rootBundle.loadString(_vocabAsset);
    final vocabulary = Vocabulary.fromString(vocabContent);
    return WordPieceTokenizer(vocab: vocabulary);
  }

  Future<String> _resolveModelAssetPath() async {
    Object? lastError;

    try {
      await rootBundle.load(_modelAsset);
      return _modelAsset;
    } catch (error) {
      lastError = error;
    }

    throw StateError(
      'Could not find ONNX model in assets. Tried: $_modelAsset. '
      'Last error: $lastError',
    );
  }

  Future<OrtSession> _createSessionWithFallbacks(String modelAsset) async {
    Object? assetError;

    try {
      return await _runtime.createSessionFromAsset(modelAsset);
    } catch (error) {
      assetError = error;
    }

    if (!kIsWeb) {
      throw StateError(
        'Failed to create ONNX session from asset "$modelAsset". '
        'Error: $assetError',
      );
    }

    final attempted = <String>[];
    Object? lastError = assetError;

    final webPaths = <String>{
      modelAsset,
      'assets/$modelAsset',
      Uri.base.resolve(modelAsset).toString(),
      Uri.base.resolve('assets/$modelAsset').toString(),
    };

    for (final path in webPaths) {
      attempted.add(path);
      try {
        return await _runtime.createSession(path);
      } catch (error) {
        lastError = error;
      }
    }

    throw StateError(
      'Failed to create ONNX session on web. '
      'Asset key: "$modelAsset". '
      'Tried createSessionFromAsset and URLs: $attempted. '
      'Last error: $lastError',
    );
  }

  int _argmax(List<double> values) {
    var bestIndex = 0;
    var bestValue = values.first;
    for (var index = 1; index < values.length; index++) {
      if (values[index] > bestValue) {
        bestValue = values[index];
        bestIndex = index;
      }
    }
    return bestIndex;
  }

  List<double> _softmax(List<double> logits) {
    final maxValue = logits.reduce(max);
    final exps = logits.map((value) => exp(value - maxValue)).toList();
    final sumExps = exps.reduce((a, b) => a + b);
    return exps.map((value) => value / sumExps).toList();
  }
}
