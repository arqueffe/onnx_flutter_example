import 'dart:async';

import 'package:flutter/material.dart';

import '../data/emotion_inference_service.dart';

class EmotionPage extends StatefulWidget {
  const EmotionPage({super.key});

  @override
  State<EmotionPage> createState() => _EmotionPageState();
}

class _EmotionPageState extends State<EmotionPage> {
  final TextEditingController _controller = TextEditingController();
  final EmotionInferenceService _inferenceService = EmotionInferenceService();

  List<EmotionLabelConfidence> _confidences = const [];
  String? _predictedEmotion;
  double? _confidence;
  TokenizationStats? _tokenizationStats;
  double? _inferenceMs;
  String? _statusMessage;

  bool _isLoadingModel = true;
  bool _isTokenizing = false;
  bool _isRunningInference = false;
  bool _tokenizeOnTextChange = false;
  bool _inferOnTextChange = false;

  int _latestRequestId = 0;

  @override
  void initState() {
    super.initState();
    _controller.addListener(_onTextChanged);
    _loadModel();
  }

  @override
  void dispose() {
    _controller.removeListener(_onTextChanged);
    _controller.dispose();
    unawaited(_inferenceService.dispose());
    super.dispose();
  }

  void _onTextChanged() {
    if (!_tokenizeOnTextChange && !_inferOnTextChange) {
      return;
    }

    unawaited(_processCurrentText(autoTriggered: true));
  }

  Future<void> _loadModel() async {
    setState(() {
      _isLoadingModel = true;
      _statusMessage = 'Loading model...';
    });

    try {
      await _inferenceService.load();

      if (!mounted) {
        return;
      }

      setState(() {
        _statusMessage = null;
      });
    } catch (error) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage =
            'Failed to load model. Convert and place bert-emotion/bert-emotion.onnx first.\n$error';
      });
    } finally {
      if (mounted) {
        setState(() {
          _isLoadingModel = false;
        });
      }
    }
  }

  Future<void> _runInference() async {
    await _processCurrentText(
      runTokenization: true,
      runInference: true,
      autoTriggered: false,
    );
  }

  Future<void> _processCurrentText({
    bool? runTokenization,
    bool? runInference,
    required bool autoTriggered,
  }) async {
    final text = _controller.text.trim();
    if (text.isEmpty || !_inferenceService.isReady || _isLoadingModel) {
      return;
    }

    final shouldRunInference = runInference ?? _inferOnTextChange;
    final shouldRunTokenization = runTokenization ?? _tokenizeOnTextChange;

    if (!shouldRunTokenization && !shouldRunInference) {
      return;
    }

    if (_isTokenizing || _isRunningInference) {
      return;
    }

    final requestId = ++_latestRequestId;

    setState(() {
      _isTokenizing = shouldRunTokenization || shouldRunInference;
      _isRunningInference = shouldRunInference;
      _statusMessage = shouldRunInference
          ? 'Running inference...'
          : 'Running tokenization...';
    });

    try {
      EmotionTokenizationResult? tokenized;

      if (shouldRunTokenization || shouldRunInference) {
        tokenized = await _inferenceService.tokenize(text);
      }

      if (!mounted || requestId != _latestRequestId) {
        return;
      }

      if (shouldRunInference && tokenized != null) {
        final result = await _inferenceService.inferFromTokenization(tokenized);

        if (!mounted || requestId != _latestRequestId) {
          return;
        }

        setState(() {
          _predictedEmotion = result.emotion;
          _confidence = result.confidence;
          _confidences = result.confidences;
          _tokenizationStats = result.tokenizationStats;
          _inferenceMs = result.inferenceMs;
          _statusMessage = null;
        });
        return;
      }

      if (shouldRunTokenization && tokenized != null) {
        final tokenizedResult = tokenized;
        setState(() {
          _tokenizationStats = tokenizedResult.stats;
          _inferenceMs = null;
          _statusMessage = null;
        });
      }
    } catch (error) {
      if (!mounted || requestId != _latestRequestId) {
        return;
      }
      setState(() {
        _statusMessage = 'Inference failed: $error';
      });
    } finally {
      if (mounted && requestId == _latestRequestId) {
        setState(() {
          _isTokenizing = false;
          _isRunningInference = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final freezeRunInferenceButton = _inferOnTextChange;

    return Scaffold(
      appBar: AppBar(title: const Text('BERT Emotion Inference')),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 560),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                TextField(
                  controller: _controller,
                  minLines: 2,
                  maxLines: 4,
                  decoration: const InputDecoration(
                    border: OutlineInputBorder(),
                    labelText: 'Text',
                    hintText: 'Write text to detect emotion...',
                  ),
                ),
                const SizedBox(height: 12),
                FilledButton(
                  onPressed:
                      freezeRunInferenceButton ||
                          _isLoadingModel ||
                          _isTokenizing ||
                          _isRunningInference
                      ? null
                      : _runInference,
                  child: Text(
                    freezeRunInferenceButton
                        ? 'Run inference'
                        : (_isRunningInference
                              ? 'Running...'
                              : 'Run inference'),
                  ),
                ),
                const SizedBox(height: 8),
                SwitchListTile.adaptive(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Tokenize on text change'),
                  value: _tokenizeOnTextChange,
                  onChanged: (value) {
                    setState(() {
                      _tokenizeOnTextChange = value;
                    });
                    if (value && _controller.text.trim().isNotEmpty) {
                      unawaited(_processCurrentText(autoTriggered: true));
                    }
                  },
                ),
                SwitchListTile.adaptive(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Infer on text change'),
                  value: _inferOnTextChange,
                  onChanged: (value) {
                    setState(() {
                      _inferOnTextChange = value;
                    });
                    if (value && _controller.text.trim().isNotEmpty) {
                      unawaited(_processCurrentText(autoTriggered: true));
                    }
                  },
                ),
                const SizedBox(height: 12),
                if (_isLoadingModel) const LinearProgressIndicator(),
                SizedBox(
                  height: 44,
                  child: _statusMessage == null
                      ? null
                      : Align(
                          alignment: Alignment.centerLeft,
                          child: Text(
                            _statusMessage!,
                            maxLines: 2,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: Theme.of(context).colorScheme.error,
                            ),
                          ),
                        ),
                ),
                if (_predictedEmotion != null && _confidence != null)
                  Text(
                    'Emotion: $_predictedEmotion (${(_confidence! * 100).toStringAsFixed(2)}%)',
                    style: Theme.of(context).textTheme.titleMedium,
                    textAlign: TextAlign.center,
                  ),
                if (_tokenizationStats != null) ...[
                  const SizedBox(height: 12),
                  Text(
                    'Tokenization: ${_tokenizationStats!.tokenizationMs.toStringAsFixed(2)} ms · '
                    'seq=${_tokenizationStats!.sequenceLength} · '
                    'non-pad=${_tokenizationStats!.nonPaddingTokenCount}',
                  ),
                  if (_tokenizationStats!.wasTruncated)
                    Text(
                      'Input is too long and was truncated to '
                      '${_tokenizationStats!.maxSequenceLength} tokens.',
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                ],
                if (_inferenceMs != null) ...[
                  const SizedBox(height: 4),
                  Text('Inference: ${_inferenceMs!.toStringAsFixed(2)} ms'),
                ],
                if (_confidences.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  const Text('All emotions and confidence:'),
                  const SizedBox(height: 6),
                  ..._confidences.map(
                    (entry) => Text(
                      '${entry.label}: ${(entry.confidence * 100).toStringAsFixed(2)}%',
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}
