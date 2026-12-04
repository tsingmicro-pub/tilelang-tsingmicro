// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- TsmIR.cpp - Python bindings for the builder --*- C++ -*-===//

#include "RunMlirPipeline.h"
#include "TileBuilder.h"

#include "mlir/Transforms/Passes.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace mlir;
using namespace mlir::xta;

namespace {

Type parseElementType(MLIRContext &context, const std::string &dtype) {
  Builder builder(&context);
  if (dtype == "f16")
    return builder.getF16Type();
  if (dtype == "bf16")
    return builder.getBF16Type();
  if (dtype == "f32")
    return builder.getF32Type();
  if (dtype == "i8")
    return builder.getIntegerType(8);
  if (dtype == "i32")
    return builder.getIntegerType(32);
  throw std::runtime_error("tilelang_tsm_exchange: unsupported element type: " +
                           dtype);
}

ElementwiseKind parseElementwiseKind(const std::string &op) {
  if (op == "add")
    return ElementwiseKind::Add;
  if (op == "sub")
    return ElementwiseKind::Sub;
  if (op == "mul")
    return ElementwiseKind::Mul;
  if (op == "div")
    return ElementwiseKind::Div;
  if (op == "max")
    return ElementwiseKind::Max;
  if (op == "min")
    return ElementwiseKind::Min;
  if (op == "eq")
    return ElementwiseKind::Eq;
  if (op == "ne")
    return ElementwiseKind::Ne;
  if (op == "lt")
    return ElementwiseKind::Lt;
  if (op == "le")
    return ElementwiseKind::Le;
  if (op == "gt")
    return ElementwiseKind::Gt;
  if (op == "ge")
    return ElementwiseKind::Ge;
  throw std::runtime_error(
      "tilelang_tsm_exchange: unsupported elementwise op: " + op);
}

UnaryKind parseUnaryKind(const std::string &op) {
  if (op == "abs")
    return UnaryKind::Abs;
  if (op == "sqrt")
    return UnaryKind::Sqrt;
  if (op == "rsqrt")
    return UnaryKind::Rsqrt;
  if (op == "exp")
    return UnaryKind::Exp;
  if (op == "exp2")
    return UnaryKind::Exp2;
  if (op == "log2")
    return UnaryKind::Log2;
  if (op == "ln")
    return UnaryKind::Ln;
  if (op == "tanh")
    return UnaryKind::Tanh;
  if (op == "sigmoid")
    return UnaryKind::Sigmoid;
  if (op == "neg")
    return UnaryKind::Neg;
  if (op == "recip")
    return UnaryKind::Recip;
  if (op == "sin")
    return UnaryKind::Sin;
  if (op == "cos")
    return UnaryKind::Cos;
  if (op == "erf")
    return UnaryKind::Erf;
  if (op == "floor")
    return UnaryKind::Floor;
  if (op == "ceil")
    return UnaryKind::Ceil;
  if (op == "trunc")
    return UnaryKind::Trunc;
  if (op == "round")
    return UnaryKind::Round;
  throw std::runtime_error("tilelang_tsm_exchange: unsupported unary op: " +
                           op);
}

ReduceKind parseReduceKind(const std::string &kind) {
  if (kind == "sum")
    return ReduceKind::Sum;
  if (kind == "avg")
    return ReduceKind::Avg;
  if (kind == "max")
    return ReduceKind::Max;
  if (kind == "min")
    return ReduceKind::Min;
  if (kind == "mul")
    return ReduceKind::Mul;
  throw std::runtime_error("tilelang_tsm_exchange: unsupported reduce kind: " +
                           kind);
}

AtomicKind parseAtomicKind(const std::string &kind) {
  if (kind == "add")
    return AtomicKind::Add;
  if (kind == "min")
    return AtomicKind::Min;
  if (kind == "max")
    return AtomicKind::Max;
  if (kind == "mul")
    return AtomicKind::Mul;
  throw std::runtime_error("tilelang_tsm_exchange: unsupported atomic kind: " +
                           kind);
}

BroadcastKind parseBroadcastKind(const std::string &broadcast) {
  if (broadcast.empty() || broadcast == "none")
    return BroadcastKind::None;
  if (broadcast == "outer")
    return BroadcastKind::Outer;
  if (broadcast == "inner")
    return BroadcastKind::Inner;
  if (broadcast == "scalar")
    return BroadcastKind::Scalar;
  if (broadcast == "axes")
    return BroadcastKind::Axes;
  throw std::runtime_error(
      "tilelang_tsm_exchange: unsupported broadcast kind: " + broadcast);
}

MemorySpace parseMemorySpace(const std::string &space) {
  if (space.empty() || space == "global")
    return MemorySpace::Global;
  if (space == "shared")
    return MemorySpace::Shared;
  if (space == "local")
    return MemorySpace::Local;
  if (space == "register")
    return MemorySpace::Register;
  throw std::runtime_error("tilelang_tsm_exchange: unsupported memory space: " +
                           space);
}

} // namespace

PYBIND11_MODULE(tilelang_tsm_exchange, m) {
  m.doc() = "TileLang backend-neutral MLIR builder and TX81 pass runner";

  registerCanonicalizerPass();

  m.def(
      "run_mlir_pipeline",
      [](const std::string &moduleText,
         const std::vector<std::string> &passes) {
        return runMlirPipeline(moduleText, passes);
      },
      py::arg("module_text"), py::arg("passes"),
      "Parse an MLIR module and run TX81 dialect passes in-process.");

  py::class_<TileBuilder>(m, "TileBuilder")
      .def(py::init<>())
      .def(
          "buffer_param",
          [](TileBuilder &self, std::vector<int64_t> shape,
             const std::string &dtype) {
            return self.bufferParam(llvm::ArrayRef<int64_t>(shape),
                                    parseElementType(self.getContext(), dtype));
          },
          py::arg("shape"), py::arg("dtype") = "f32")
      .def(
          "scalar_param",
          [](TileBuilder &self, const std::string &dtype) {
            return self.scalarParam(parseElementType(self.getContext(), dtype));
          },
          py::arg("dtype"))
      .def("program_id", &TileBuilder::programId, py::arg("axis"))
      .def(
          "alloc",
          [](TileBuilder &self, std::vector<int64_t> shape,
             const std::string &dtype, const std::string &memory_space,
             int64_t alignment, const std::string &layout) {
            return self.alloc(llvm::ArrayRef<int64_t>(shape),
                              parseElementType(self.getContext(), dtype),
                              parseMemorySpace(memory_space), alignment,
                              layout);
          },
          py::arg("shape"), py::arg("dtype") = "f32",
          py::arg("memory_space") = "global", py::arg("alignment") = 0,
          py::arg("layout") = "")
      .def(
          "copy",
          [](TileBuilder &self, TileBuilder::ValueHandle src,
             TileBuilder::ValueHandle dst,
             const std::string &layout) { self.copy(src, dst, layout); },
          py::arg("src"), py::arg("dst"), py::arg("layout") = "")
      .def(
          "index_linear",
          [](TileBuilder &self, int64_t constant,
             std::vector<std::pair<int64_t, int64_t>> terms) {
            return self.indexLinear(constant, llvm::ArrayRef(terms));
          },
          py::arg("constant"), py::arg("terms"))
      .def("index_div", &TileBuilder::indexDiv, py::arg("value"),
           py::arg("divisor"))
      .def("index_mod", &TileBuilder::indexMod, py::arg("value"),
           py::arg("divisor"))
      .def("index_min", &TileBuilder::indexMin, py::arg("lhs"), py::arg("rhs"))
      .def("index_max", &TileBuilder::indexMax, py::arg("lhs"), py::arg("rhs"))
      .def("load_scalar", &TileBuilder::loadScalar, py::arg("src"),
           py::arg("offset"), py::arg("shared"))
      .def(
          "copy_1d",
          [](TileBuilder &self, TileBuilder::ValueHandle src,
             TileBuilder::ValueHandle dst, TileBuilder::ValueHandle srcOffset,
             TileBuilder::ValueHandle dstOffset, TileBuilder::ValueHandle count,
             const std::string &layout) {
            self.copy1d(src, dst, srcOffset, dstOffset, count, layout);
          },
          py::arg("src"), py::arg("dst"), py::arg("src_offset"),
          py::arg("dst_offset"), py::arg("count"), py::arg("layout") = "")
      .def("loop_begin", &TileBuilder::loopBegin, py::arg("upper"))
      .def("loop_end", &TileBuilder::loopEnd)
      .def(
          "compare_int",
          [](TileBuilder &self, TileBuilder::ValueHandle lhs,
             TileBuilder::ValueHandle rhs, const std::string &kind) {
            return self.compareInt(lhs, rhs, kind);
          },
          py::arg("lhs"), py::arg("rhs"), py::arg("kind"))
      .def("bool_and", &TileBuilder::boolAnd, py::arg("lhs"), py::arg("rhs"))
      .def("bool_or", &TileBuilder::boolOr, py::arg("lhs"), py::arg("rhs"))
      .def("bool_not", &TileBuilder::boolNot, py::arg("value"))
      .def("if_begin", &TileBuilder::ifBegin, py::arg("condition"),
           py::arg("with_else"))
      .def("else_begin", &TileBuilder::elseBegin)
      .def("if_end", &TileBuilder::ifEnd)
      .def(
          "copy_region",
          [](TileBuilder &self, TileBuilder::ValueHandle src,
             TileBuilder::ValueHandle dst, TileBuilder::ValueHandle srcOffset,
             TileBuilder::ValueHandle dstOffset, std::vector<int64_t> extents,
             std::vector<int64_t> srcStrides, std::vector<int64_t> dstStrides,
             const std::string &layout) {
            self.copyTile(src, dst, srcOffset, dstOffset,
                          llvm::ArrayRef<int64_t>(extents),
                          llvm::ArrayRef<int64_t>(srcStrides),
                          llvm::ArrayRef<int64_t>(dstStrides), layout);
          },
          py::arg("src"), py::arg("dst"), py::arg("src_offset"),
          py::arg("dst_offset"), py::arg("extents"), py::arg("src_strides"),
          py::arg("dst_strides"), py::arg("layout") = "")
      .def("fill", &TileBuilder::fill, py::arg("dst"), py::arg("value"))
      .def(
          "elementwise",
          [](TileBuilder &self, std::vector<int64_t> inputs, int64_t output,
             const std::string &op, const std::string &broadcast,
             std::optional<double> value, std::vector<int64_t> axes) {
            self.elementwise(llvm::ArrayRef<int64_t>(inputs), output,
                             parseElementwiseKind(op),
                             parseBroadcastKind(broadcast), value, axes);
          },
          py::arg("inputs"), py::arg("output"), py::arg("op"),
          py::arg("broadcast") = "none", py::arg("value") = py::none(),
          py::arg("axes") = std::vector<int64_t>{})
      .def("pad", &TileBuilder::pad, py::arg("src"), py::arg("dst"),
           py::arg("inner"), py::arg("fill") = py::none())
      .def(
          "select",
          [](TileBuilder &self, TileBuilder::ValueHandle condition,
             TileBuilder::ValueHandle trueValue,
             TileBuilder::ValueHandle falseValue,
             TileBuilder::ValueHandle output) {
            self.select(condition, trueValue, falseValue, output);
          },
          py::arg("condition"), py::arg("true_value"), py::arg("false_value"),
          py::arg("output"))
      .def(
          "unary",
          [](TileBuilder &self, TileBuilder::ValueHandle input,
             TileBuilder::ValueHandle output, const std::string &op) {
            self.unary(input, output, parseUnaryKind(op));
          },
          py::arg("input"), py::arg("output"), py::arg("op"))
      .def(
          "reduce",
          [](TileBuilder &self, TileBuilder::ValueHandle src,
             TileBuilder::ValueHandle dst, const std::string &kind,
             int32_t axis) {
            self.reduce(src, dst, parseReduceKind(kind), axis);
          },
          py::arg("src"), py::arg("dst"), py::arg("kind"), py::arg("axis"))
      .def("cumsum", &TileBuilder::cumsum, py::arg("src"), py::arg("dst"),
           py::arg("axis"), py::arg("reverse") = false)
      .def(
          "atomic",
          [](TileBuilder &self, TileBuilder::ValueHandle src,
             TileBuilder::ValueHandle dst, const std::string &kind) {
            self.atomic(src, dst, parseAtomicKind(kind));
          },
          py::arg("src"), py::arg("dst"), py::arg("kind"))
      .def("gemm", &TileBuilder::gemm, py::arg("src_a"), py::arg("src_b"),
           py::arg("dst"), py::arg("m"), py::arg("n"), py::arg("k"),
           py::arg("transpose_a") = false, py::arg("transpose_b") = false,
           py::arg("accumulate") = false, py::arg("c_prime") = true,
           py::arg("c_drain") = true)
      .def("sync", &TileBuilder::sync)
      .def("print", &TileBuilder::print)
      .def("verify_and_print", &TileBuilder::verifyAndPrint)
      .def("run_pipeline", &TileBuilder::runPipeline, py::arg("passes"));
}
