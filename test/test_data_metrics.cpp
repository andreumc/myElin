#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Matrixd;
using myelin::Matrixf;
using myelin::NoGradGuard;
using myelin::softmax_cross_entropy_loss;
using myelin::Tensord;
using myelin::Tensorf;
namespace data = myelin::data;
namespace metrics = myelin::metrics;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

bool approx(double a, double b, double tol = 1e-9) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

template <typename Exc, typename Fn>
void check_throws(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

struct ScopedFileRemover {
  std::string path;
  ~ScopedFileRemover() { std::remove(path.c_str()); }
};

void test_standard_scaler() {
  // Col 0: [1, 3, 5, 7] -> mean=4, std=sqrt(5)
  // Col 1: [5, 5, 5, 5] -> constante (mean=5, std=0 -> scale=1, salida=0)
  Matrixd X(4, 2);
  X << 1.0, 5.0,
       3.0, 5.0,
       5.0, 5.0,
       7.0, 5.0;

  data::StandardScalerd scaler;
  check(!scaler.is_fitted(), "StandardScaler debe iniciar sin ajustar");
  check_throws<std::logic_error>(
      [&]() { (void)scaler.transform(X); },
      "transform() antes de fit() debe lanzar logic_error");

  const Matrixd Z = scaler.fit_transform(X);
  check(scaler.is_fitted() && scaler.num_features() == 2,
        "StandardScaler ajustado debe reportar 2 features");
  check(approx(scaler.mean()(0), 4.0) && approx(scaler.mean()(1), 5.0),
        "StandardScaler media incorrecta");
  check(approx(scaler.std_dev()(0), std::sqrt(5.0)) &&
            approx(scaler.std_dev()(1), 0.0),
        "StandardScaler std_dev incorrecta");
  check(approx(scaler.scale()(1), 1.0),
        "Columna constante debe usar scale=1 sin dividir por 0");

  check(Z.allFinite(), "StandardScaler salida debe ser finita");
  check(approx(Z.col(0).mean(), 0.0), "Col 0 estandarizada debe tener media 0");
  check(Z.col(1).isZero(), "Columna constante estandarizada debe ser 0");

  const Matrixd X_rec = scaler.inverse_transform(Z);
  check(X_rec.isApprox(X, 1e-12),
        "StandardScaler inverse_transform debe recuperar X");

  // Sobrecarga sobre Tensor + matriz 0 filas
  Tensorf Xf = Tensorf::from_matrix(X.cast<float>(), false);
  data::StandardScalerf scaler_f;
  Tensorf Zf = scaler_f.fit_transform(Xf);
  check(Zf.rows() == 4 && Zf.cols() == 2 && Zf.const_view().allFinite(),
        "StandardScalerf sobre Tensor debe funcionar");
  Matrixd empty_x(0, 2);
  Matrixd empty_z = scaler.transform(empty_x);
  check(empty_z.rows() == 0 && empty_z.cols() == 2,
        "StandardScaler sobre 0 filas debe preservar columnas");

  check_throws<std::invalid_argument>(
      [&]() { (void)scaler.transform(Matrixd::Ones(2, 3)); },
      "transform() con columnas distintas debe lanzar invalid_argument");
  check_throws<std::invalid_argument>(
      []() { data::StandardScalerd bad(0.0); },
      "StandardScaler eps <= 0 debe lanzar invalid_argument");
}

void test_minmax_scaler_and_helpers() {
  // Col 0: [-2, 0, 2, 6] -> min=-2, max=6, range=8
  // Col 1: [3, 3, 3, 3]  -> constante
  Matrixd X(4, 2);
  X << -2.0, 3.0,
        0.0, 3.0,
        2.0, 3.0,
        6.0, 3.0;

  // Rango [-1, 1]
  data::MinMaxScalerd scaler(-1.0, 1.0);
  const Matrixd Z = scaler.fit_transform(X);
  check(approx(Z(0, 0), -1.0) && approx(Z(2, 0), 0.0) && approx(Z(3, 0), 1.0),
        "MinMaxScaler[-1, 1] valores incorrectos");
  check(approx(Z(0, 1), -1.0) && approx(Z(3, 1), -1.0),
        "MinMaxScaler en columna constante debe emitir feature_min");

  const Matrixd X_rec = scaler.inverse_transform(Z);
  check(X_rec.isApprox(X, 1e-12),
        "MinMaxScaler inverse_transform debe recuperar X");

  // one_hot_encode y argmax_rows
  const std::vector<Eigen::Index> labels = {2, 0, 1, 2};
  const Matrixd oh = data::one_hot_encode<double>(labels, 3);
  check(oh.rows() == 4 && oh.cols() == 3 && oh(0, 2) == 1.0 && oh(1, 0) == 1.0,
        "one_hot_encode incorrecto");
  check(data::argmax_rows(oh) == labels,
        "argmax_rows(one_hot_encode) debe recuperar las etiquetas");

  check_throws<std::invalid_argument>(
      []() { data::MinMaxScalerd bad(1.0, 1.0); },
      "MinMaxScaler con feature_min >= feature_max debe lanzar");
  check_throws<std::out_of_range>(
      []() { (void)data::one_hot_encode<double>({0, 3}, 3); },
      "one_hot_encode con etiqueta >= num_classes debe lanzar out_of_range");
}

void test_csv_parsing_and_roundtrip() {
  // 1) Parseo en memoria con BOM UTF-8, CRLF, espacios, delimitador ';' y comillas
  const std::string raw =
      "\xEF\xBB\xBF\"x,0\"; x1 ; label\r\n"
      "  1.5 ; -2.25 ; 0 \r\n"
      "\r\n"
      " 3.0 ;  4.5  ; 1\r\n"
      "-0.5 ;  0.25 ; 2\r\n";

  std::istringstream iss(raw);
  data::CsvOptions opts;
  opts.delimiter = ';';
  opts.has_header = true;
  const auto tbl = data::parse_csv<double>(iss, opts);

  check(tbl.rows() == 3 && tbl.cols() == 3, "parse_csv dimensiones incorrectas");
  check(tbl.headers.size() == 3 && tbl.headers[0] == "x,0" &&
            tbl.headers[2] == "label",
        "parse_csv cabeceras con comillas/BOM incorrectas");
  check(approx(tbl.data(0, 0), 1.5) && approx(tbl.data(0, 1), -2.25) &&
            approx(tbl.data(2, 2), 2.0),
        "parse_csv valores numéricos incorrectos");

  // 2) Conversión a dataset de clasificación (label_col=-1, inferido num_classes=3)
  const auto cls_ds = data::make_classification_dataset(tbl, -1, 0);
  check(cls_ds.size() == 3 && cls_ds.input_dim() == 2 &&
            cls_ds.target_dim() == 3,
        "make_classification_dataset forma incorrecta");
  check(cls_ds.targets()(2, 2) == 1.0 && cls_ds.targets()(1, 1) == 1.0,
        "make_classification_dataset one-hot incorrecto");

  // 3) Escritura + carga desde disco con limpieza RAII
  const std::string tmp_path = "test_data_metrics_tmp.csv";
  {
    ScopedFileRemover cleanup{tmp_path};
    Matrixd mat(3, 4);
    mat << 1.0, 2.0, 10.5, 20.5,
           3.0, 4.0, 30.5, 40.5,
           5.0, 6.0, 50.5, 60.5;
    data::write_csv(tmp_path, mat, {"f1", "f2", "y1", "y2"});

    const auto loaded = data::load_csv<double>(tmp_path);
    check(loaded.headers.size() == 4 && loaded.headers[3] == "y2",
          "load_csv cabeceras tras write_csv incorrectas");
    check(loaded.data.isApprox(mat, 1e-8),
          "load_csv debe recuperar la matriz escrita por write_csv");

    const auto reg_ds = data::load_csv_dataset<double>(tmp_path, {-2, -1});
    check(reg_ds.input_dim() == 2 && reg_ds.target_dim() == 2 &&
              approx(reg_ds.targets()(1, 0), 30.5) &&
              approx(reg_ds.targets()(2, 1), 60.5),
          "load_csv_dataset con índices negativos incorrecto");
  }

  // 4) Casos de error en CSV
  check_throws<std::invalid_argument>(
      []() {
        std::istringstream bad("a,b\n1,2\n3,4,5\n");
        (void)data::parse_csv<double>(bad);
      },
      "CSV con filas irregulares debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() {
        std::istringstream bad("a,b\n1,not_a_number\n");
        (void)data::parse_csv<double>(bad);
      },
      "CSV con token no numérico debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() {
        std::istringstream bad("a,b\n1,NaN\n");
        (void)data::parse_csv<double>(bad);
      },
      "CSV con NaN debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      []() {
        std::istringstream bad("a,b\n");
        (void)data::parse_csv<double>(bad);
      },
      "CSV sin filas de datos debe lanzar invalid_argument");

  check_throws<std::runtime_error>(
      []() { (void)data::load_csv<double>("/no_existe_myelin_dir/x.csv"); },
      "load_csv en ruta inexistente debe lanzar runtime_error");
}

void test_metrics_regression_and_classification() {
  // 1) Regresión
  {
    Matrixd yt(4, 1);
    yt << 1.0, 2.0, 3.0, 4.0;
    Matrixd yp(4, 1);
    yp << 1.0, 2.0, 2.0, 5.0; // errores: 0, 0, -1, 1 -> mse=0.5, mae=0.5

    check(approx(metrics::mse(yt, yp), 0.5), "metrics::mse incorrecto");
    check(approx(metrics::rmse(yt, yp), std::sqrt(0.5)),
          "metrics::rmse incorrecto");
    check(approx(metrics::mae(yt, yp), 0.5), "metrics::mae incorrecto");
    // y_mean = 2.5, ss_tot = 2.25+0.25+0.25+2.25 = 5.0, ss_res = 2.0 -> R2 = 0.6
    check(approx(metrics::r2_score(yt, yp), 0.6), "metrics::r2_score incorrecto");

    // Sobrecarga sobre Tensor
    Tensord tyt = Tensord::from_matrix(yt, false);
    Tensord typ = Tensord::from_matrix(yp, false);
    check(approx(metrics::r2_score(tyt, typ), 0.6),
          "metrics::r2_score sobre Tensor incorrecto");

    // Caso límite: target constante
    Matrixd yc = Matrixd::Constant(3, 1, 5.0);
    check(approx(metrics::r2_score(yc, yc), 1.0),
          "r2_score constante perfecto debe ser 1.0");
    check(approx(metrics::r2_score(yc, Matrixd::Constant(3, 1, 4.0)), 0.0),
          "r2_score constante imperfecto debe ser 0.0");
  }

  // 2) Clasificación multiclase (incluye clase 2 sin predicciones)
  {
    // real: 0, 0, 1, 1, 2
    // pred: 0, 1, 1, 1, 0
    // cm = [[1, 1, 0],
    //       [0, 2, 0],
    //       [1, 0, 0]]
    const std::vector<Eigen::Index> yt = {0, 0, 1, 1, 2};
    const std::vector<Eigen::Index> yp = {0, 1, 1, 1, 0};

    const auto rep = metrics::classification_report(yt, yp, 3);
    check(rep.total_samples == 5, "total_samples debe ser 5");
    check(approx(rep.accuracy, 0.6), "accuracy debe ser 3/5 = 0.6");
    check(rep.confusion(0, 0) == 1 && rep.confusion(0, 1) == 1 &&
              rep.confusion(1, 1) == 2 && rep.confusion(2, 0) == 1,
          "confusion_matrix entradas incorrectas");

    // Clase 0: tp=1, col_sum=2 (p=0.5), row_sum=2 (r=0.5), f1=0.5
    // Clase 1: tp=2, col_sum=3 (p=2/3), row_sum=2 (r=1.0), f1=0.8
    // Clase 2: tp=0, col_sum=0 (p=0.0), row_sum=1 (r=0.0), f1=0.0
    check(approx(rep.per_class[0].precision, 0.5) &&
              approx(rep.per_class[0].recall, 0.5) &&
              approx(rep.per_class[0].f1, 0.5),
          "Métricas clase 0 incorrectas");
    check(approx(rep.per_class[1].precision, 2.0 / 3.0) &&
              approx(rep.per_class[1].recall, 1.0) &&
              approx(rep.per_class[1].f1, 0.8),
          "Métricas clase 1 incorrectas");
    check(approx(rep.per_class[2].precision, 0.0) &&
              approx(rep.per_class[2].recall, 0.0) &&
              approx(rep.per_class[2].f1, 0.0),
          "Clase sin predicciones debe dar 0 sin NaN");
    check(approx(rep.macro_f1, (0.5 + 0.8 + 0.0) / 3.0),
          "macro_f1 incorrecto");
    check(approx(rep.weighted_f1, (2.0 * 0.5 + 2.0 * 0.8 + 1.0 * 0.0) / 5.0),
          "weighted_f1 incorrecto");

    const std::string text = rep.to_string({"A", "B", "C"});
    check(text.find("Macro avg") != std::string::npos &&
              text.find("Matriz de confusión") != std::string::npos,
          "ClassificationReport::to_string formato incorrecto");
  }

  // 3) Clasificación binaria (logits con threshold=0.0)
  {
    Matrixd yb(4, 1);
    yb << 0.0, 1.0, 1.0, 0.0;
    Matrixd logits(4, 1);
    logits << -1.5, 2.0, -0.2, -0.8; // acierta 3 de 4 (1 FN)

    check(approx(metrics::binary_accuracy(yb, logits, 0.0), 0.75),
          "binary_accuracy sobre logits incorrecta");
    const auto brep = metrics::binary_classification_report(yb, logits, 0.0);
    check(brep.confusion(1, 0) == 1 && brep.confusion(1, 1) == 1 &&
              approx(brep.per_class[1].precision, 1.0) &&
              approx(brep.per_class[1].recall, 0.5),
          "binary_classification_report incorrecto");
  }
}

void test_end_to_end_csv_scaler_and_report() {
  // Genera un CSV en memoria con 3 clusters mal escalados ->
  // parse_csv -> train_val_split -> StandardScaler -> DataLoader ->
  // nn::Sequential + AdamW -> ClassificationReport
  std::mt19937 rng(2026);
  std::normal_distribution<double> n0(0.0, 0.25);

  std::ostringstream csv_stream;
  csv_stream << "sensor_a,sensor_b,clase\n";
  const double centers[3][2] = {{-2.0, -1.5}, {2.0, -1.0}, {0.0, 2.2}};
  for (int cls = 0; cls < 3; ++cls) {
    for (int i = 0; i < 40; ++i) {
      const double a = (centers[cls][0] + n0(rng)) * 100.0 + 500.0;
      const double b = (centers[cls][1] + n0(rng)) * 0.01 - 2.0;
      csv_stream << a << "," << b << "," << cls << "\n";
    }
  }

  std::istringstream iss(csv_stream.str());
  const auto tbl = data::parse_csv<float>(iss);
  const auto full_ds = data::make_classification_dataset(tbl, -1, 3);
  auto [train_raw, val_raw] = data::train_val_split(full_ds, 0.25, true, 42ULL);

  // Ajusta el scaler SOLO sobre train (sin fuga de datos hacia val)
  data::StandardScalerf scaler;
  data::TensorDatasetf train_ds(scaler.fit_transform(train_raw.inputs()),
                                train_raw.targets());
  const Matrixf x_val_scaled = scaler.transform(val_raw.inputs());

  data::DataLoaderf loader(train_ds, 16, true, false, 42ULL);

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 16, true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(16, 3, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt(model.parameters(), 0.03f, 0.9f, 0.999f, 1e-8f, 1e-4f);

  for (int epoch = 0; epoch < 50; ++epoch) {
    model.train();
    for (const auto &batch : loader) {
      opt.zero_grad();
      Tensorf loss =
          softmax_cross_entropy_loss(batch.targets, model(batch.inputs));
      loss.backward();
      opt.step();
    }
  }

  model.eval();
  NoGradGuard ng;
  Tensorf val_logits = model(Tensorf::from_matrix(x_val_scaled, false));
  Tensorf val_targets = Tensorf::from_matrix(val_raw.targets(), false);

  const auto report = metrics::classification_report(val_targets, val_logits);
  check(report.accuracy >= 0.95 && report.macro_f1 >= 0.95,
        "Pipeline CSV + StandardScaler + DataLoader + Report debe superar 95%");
}

} // namespace

int main() {
  test_standard_scaler();
  test_minmax_scaler_and_helpers();
  test_csv_parsing_and_roundtrip();
  test_metrics_regression_and_classification();
  test_end_to_end_csv_scaler_and_report();

  if (g_failures > 0) {
    std::cerr << "test_data_metrics: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_data_metrics: OK\n";
  return 0;
}
