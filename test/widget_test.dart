import 'package:flutter_test/flutter_test.dart';

import 'package:onnx_flutter_example/main.dart';

void main() {
  testWidgets('Emotion page shows input and run button', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const MyApp());
    await tester.pump();

    expect(find.text('BERT Emotion Inference'), findsOneWidget);
    expect(find.text('Run inference'), findsOneWidget);
    expect(find.text('Text'), findsOneWidget);
  });
}
