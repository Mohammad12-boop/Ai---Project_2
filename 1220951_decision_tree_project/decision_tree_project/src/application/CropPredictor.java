package application;

import javafx.application.Application;
import javafx.application.Platform;
import javafx.embed.swing.SwingNode;
import javafx.geometry.Insets;
import javafx.scene.Scene;
import javafx.scene.control.*;
import javafx.scene.layout.*;
import javafx.stage.Stage;
import weka.classifiers.Classifier;
import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.*;
import weka.core.converters.ConverterUtils.DataSource;
import weka.gui.treevisualizer.PlaceNode2;
import weka.gui.treevisualizer.TreeVisualizer;

import javax.swing.*;
import java.io.FileInputStream;
import java.io.ObjectInputStream;
import java.util.ArrayList;
import java.util.Random;

public class CropPredictor extends Application {

    private Classifier classifier;
    private Instances dataModel;

    @Override
    public void start(Stage primaryStage) throws Exception {
        ObjectInputStream ois = new ObjectInputStream(new FileInputStream("crop_model.model"));
        classifier = (Classifier) ois.readObject();
        ois.close();

        ArrayList<Attribute> attributes = new ArrayList<>();
        attributes.add(new Attribute("N"));
        attributes.add(new Attribute("P"));
        attributes.add(new Attribute("K"));
        attributes.add(new Attribute("temperature"));
        attributes.add(new Attribute("humidity"));
        attributes.add(new Attribute("ph"));
        attributes.add(new Attribute("rainfall"));

        ArrayList<String> classValues = new ArrayList<>();
        String[] crops = {
            "rice", "maize", "chickpea", "kidneybeans", "pigeonpeas", "mothbeans",
            "mungbean", "blackgram", "lentil", "pomegranate", "banana", "mango",
            "grapes", "watermelon", "muskmelon", "apple", "orange", "papaya",
            "coconut", "cotton", "jute", "coffee"
        };
        for (String crop : crops) classValues.add(crop);
        attributes.add(new Attribute("label", classValues));

        dataModel = new Instances("TestInstances", attributes, 0);
        dataModel.setClassIndex(dataModel.numAttributes() - 1);

        GridPane grid = new GridPane();
        grid.setPadding(new Insets(20));
        grid.setHgap(15);
        grid.setVgap(15);
        grid.setStyle("-fx-background-color: #f0f4f7;");

        TextField[] fields = new TextField[7];
        String[] labels = {"N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall"};

        for (int i = 0; i < labels.length; i++) {
            Label label = new Label(labels[i] + ":");
            label.setStyle("-fx-font-weight: bold;");
            fields[i] = new TextField();
            fields[i].setPromptText("Enter " + labels[i]);
            final int index = i;
            fields[i].focusedProperty().addListener((obs, oldVal, newVal) -> {
                if (newVal) {
                    fields[index].setStyle(
                        "-fx-background-radius: 10;" +
                        "-fx-border-radius: 10;" +
                        "-fx-border-color: #2575fc;" +
                        "-fx-border-width: 2;" +
                        "-fx-background-color: white;"
                    );
                } else {
                    fields[index].setStyle(
                        "-fx-background-radius: 10;" +
                        "-fx-border-radius: 10;" +
                        "-fx-border-color: #c4c4c4;" +
                        "-fx-border-width: 1.5;" +
                        "-fx-background-color: white;"
                    );
                }
            });

            grid.add(label, 0, i);
            grid.add(fields[i], 1, i);
        }

        Label resultLabel = new Label();
        resultLabel.setStyle("-fx-font-size: 14px; -fx-text-fill: green; -fx-font-weight: bold;");

        Button predictBtn = new Button("Predict");
        predictBtn.setStyle("-fx-background-color: #0984e3; -fx-text-fill: white; -fx-font-weight: bold;");

        Button treeBtn = new Button("Show Tree");
        treeBtn.setStyle("-fx-background-color: #6c5ce7; -fx-text-fill: white; -fx-font-weight: bold;");

        Button evalButton = new Button("Evaluate Model");
        evalButton.setStyle("-fx-background-color: #00b894; -fx-text-fill: white; -fx-font-weight: bold;");

        predictBtn.setOnAction(e -> {
            try {
                double[] values = new double[8];
                for (int i = 0; i < 7; i++) {
                    values[i] = Double.parseDouble(fields[i].getText());
                }
                values[7] = Utils.missingValue();

                Instance instance = new DenseInstance(1.0, values);
                dataModel.clear();
                dataModel.add(instance);

                double prediction = classifier.classifyInstance(dataModel.firstInstance());
                String predictedCrop = dataModel.classAttribute().value((int) prediction);
                resultLabel.setText("Predicted Crop: " + predictedCrop);
            } catch (Exception ex) {
                resultLabel.setText("Error: " + ex.getMessage());
            }
        });

        treeBtn.setOnAction(e -> showTree());
        evalButton.setOnAction(e -> showEvaluationResults());

        VBox buttonBox = new VBox(10, predictBtn, treeBtn, evalButton, resultLabel);
        buttonBox.setPadding(new Insets(10));

        HBox mainBox = new HBox(40, grid, buttonBox);
        mainBox.setPadding(new Insets(20));

        Scene scene = new Scene(mainBox, 500, 400);
        primaryStage.setScene(scene);
        primaryStage.setTitle("Crop Recommendation System");
        primaryStage.show();
    }

    private void showTree() {
        try {
            J48 tree = (J48) SerializationHelper.read("crop_model.model");
            
            String graph = tree.graph();
            TreeVisualizer tv = new TreeVisualizer(null, graph, new PlaceNode2());
            
            SwingNode swingNode = new SwingNode();
            SwingUtilities.invokeLater(() -> swingNode.setContent(tv));
            BorderPane root = new BorderPane(swingNode);
            Scene scene = new Scene(root, 900, 600);
            Stage treeStage = new Stage();
            treeStage.setTitle("Decision Tree");
            treeStage.setScene(scene);
            treeStage.show();

            tv.fitToScreen();
        } catch (Exception e) {
            Alert alert = new Alert(Alert.AlertType.ERROR, "Failed to load decision tree:\n" + e.getMessage(), ButtonType.OK);
            alert.show();
        }
    }

    private void showEvaluationResults() {
        new Thread(() -> {
            try {
                DataSource source = new DataSource("Crop_recommendation.arff");
                Instances data = source.getDataSet();
                data.setClassIndex(data.numAttributes() - 1);

                J48 tree = new J48();
                Evaluation eval = new Evaluation(data);
                eval.crossValidateModel(tree, data, 5, new Random(1));

                StringBuilder result = new StringBuilder();
                result.append("Model Summary:\n")
                      .append(eval.toSummaryString()).append("\n\n")
                      .append("Class Details:\n")
                      .append(eval.toClassDetailsString()).append("\n\n")
                      .append("Confusion Matrix:\n")
                      .append(eval.toMatrixString());

                Platform.runLater(() -> {
                    TextArea resultArea = new TextArea(result.toString());
                    resultArea.setEditable(false);
                    resultArea.setWrapText(true);
                    resultArea.setStyle("-fx-font-family: 'monospace'; -fx-font-size: 12;");

                    ScrollPane scrollPane = new ScrollPane(resultArea);
                    scrollPane.setFitToWidth(true);
                    scrollPane.setFitToHeight(true);

                    Scene scene = new Scene(scrollPane, 700, 500);
                    Stage resultStage = new Stage();
                    resultStage.setTitle("Model Evaluation Results");
                    resultStage.setScene(scene);
                    resultStage.show();
                });

            } catch (Exception e) {
                Platform.runLater(() -> {
                    Alert alert = new Alert(Alert.AlertType.ERROR, "Error during evaluation:\n" + e.getMessage(), ButtonType.OK);
                    alert.setHeaderText("Evaluation Error");
                    alert.show();
                });
            }
        }).start();
    }

    public static void main(String[] args) {
        launch(args);
    }
}
