import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:dart_bert_tokenizer/dart_bert_tokenizer.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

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
  final Int64List inputIds;
  final Int64List attentionMask;
  final Int64List tokenTypeIds;
  final TokenizationStats stats;

  const EmotionTokenizationResult({
    required this.inputIds,
    required this.attentionMask,
    required this.tokenTypeIds,
    required this.stats,
  });
}

class EmotionInferenceService {
  static const List<String> _modelAssetCandidates = [
    'assets/bert-emotion/model.onnx',
    'assets/bert-emotion/bert-emotion.onnx',
  ];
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
    final vocabFile = await _copyAssetToAppSupport(
      _vocabAsset,
      outputFileName: 'vocab.txt',
    );

    final tokenizer = await WordPieceTokenizer.fromVocabFile(vocabFile.path);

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

    final session = await _runtime.createSessionFromAsset(modelAsset);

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

    final inputIds = Int64List.fromList(
      encoding.ids.map((value) => value.toInt()).toList(),
    );
    final attentionMask = Int64List.fromList(
      encoding.attentionMask.map((value) => value.toInt()).toList(),
    );
    final tokenTypeIds = Int64List.fromList(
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

  Future<Directory> _assetCacheDirectory() async {
    final appSupportDir = await getApplicationSupportDirectory();
    final dir = Directory(
      '${appSupportDir.path}${Platform.pathSeparator}bert_emotion_assets',
    );
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    return dir;
  }

  Future<File> _copyAssetToAppSupport(
    String assetPath, {
    required String outputFileName,
  }) async {
    final cacheDir = await _assetCacheDirectory();
    final file = File(
      '${cacheDir.path}${Platform.pathSeparator}$outputFileName',
    );
    final data = await rootBundle.load(assetPath);
    final bytes = data.buffer.asUint8List(
      data.offsetInBytes,
      data.lengthInBytes,
    );
    await file.writeAsBytes(bytes, flush: true);
    return file;
  }

  Future<String> _resolveModelAssetPath() async {
    Object? lastError;

    for (final assetPath in _modelAssetCandidates) {
      try {
        await rootBundle.load(assetPath);
        return assetPath;
      } catch (error) {
        lastError = error;
      }
    }

    throw StateError(
      'Could not find ONNX model in assets. Tried: $_modelAssetCandidates. '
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
