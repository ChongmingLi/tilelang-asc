/*!
 * \file lower_comm.cc
 * \brief Expand team operations before scheduling and lower communication
 * primitives to device intrinsics before SplitHostDevice.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "ascend/op/builtin.h"

namespace tvm {
namespace tl {
namespace transform {

using namespace tirx;
using namespace tirx::transform;

namespace {

enum class Stage { kExpandTeam, kLowerComm, kLowerUBMem };

struct CommOp {
  Op team;
  Op primitive;
  Op device;
};

class CommLowerer : public StmtExprMutator {
public:
  explicit CommLowerer(Stage stage) : stage_(stage) {}

private:
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (stage_ == Stage::kLowerUBMem) {
      if (op->op.same_as(ascend_ubmem_wait_until_local())) {
        return LowerLocalWait(op);
      }
      return StmtExprMutator::VisitExpr_(op);
    }

    static const CommOp ops[] = {
        {ascend_team_get(), ascend_comm_read(), ascend_comm_read_impl()},
        {ascend_team_put(), ascend_comm_write(), ascend_comm_write_impl()},
        {ascend_team_put_value(), ascend_comm_write_value(),
         ascend_comm_write_value_impl()},
        {ascend_team_put_with_notify(), ascend_comm_write_with_notify(),
         ascend_comm_write_with_notify_impl()},
        {ascend_team_flush(), ascend_comm_commit(), ascend_comm_commit_impl()},
        {ascend_team_drain(), ascend_comm_drain(), ascend_comm_drain_impl()},
        {ascend_team_wait(), ascend_comm_wait_flag(),
         ascend_comm_wait_flag_impl()},
    };
    const bool expand = stage_ == Stage::kExpandTeam;
    for (const auto &entry : ops) {
      const auto &source = expand ? entry.team : entry.primitive;
      if (!op->op.same_as(source))
        continue;
      ICHECK(op->dtype.is_void());
      ICHECK_EQ(op->args.size(), static_cast<size_t>(source->num_inputs));
      if (expand) {
        return ExpandTeamOp(op, entry);
      }
      return Call(op->dtype, entry.device, op->args, op->annotations, op->span);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  static PrimExpr ExpandTeamOp(const CallNode *op, const CommOp &entry) {
    auto args = op->args;
    auto check_region = [](const PrimExpr &arg) {
      const auto *region = arg.as<CallNode>();
      ICHECK(region && region->op.same_as(Op::Get("tl.distributed.region")))
          << "AscendExpandTeamOps expects a prepared mesh region";
    };
    auto check_remote = [&](const PrimExpr &arg) {
      const auto *remote = arg.as<CallNode>();
      ICHECK(remote && remote->op.same_as(Op::Get("tl.distributed.remote")) &&
             remote->args.size() == 2U);
      check_region(remote->args[0]);
    };
    if (entry.team.same_as(ascend_team_wait())) {
      check_region(args[0]);
    } else if (entry.team.same_as(ascend_team_flush()) ||
               entry.team.same_as(ascend_team_drain())) {
      // Control operations name a channel by workspace, lane and peer.
      ICHECK_EQ(args[1].dtype(), DataType::Int(32));
      ICHECK_EQ(args[2].dtype(), DataType::Int(32));
      if (entry.team.same_as(ascend_team_drain())) {
        // Keep the read handoff until prepare_aiv_comm proves that all
        // outstanding requests on this channel are writes.
        args.push_back(IntImm(DataType::Int(32), 1));
      }
    } else {
      // (workspace, lane, remote, local region or value, [mode | flag, epoch])
      check_remote(args[2]);
      if (!entry.team.same_as(ascend_team_put_value()))
        check_region(args[3]);
      if (entry.team.same_as(ascend_team_put_with_notify()))
        check_remote(args[4]);
    }
    // Preserve the descriptor operands for the post-split launch plan. The
    // context is a device local, not an additional launch parameter.
    args.push_back(
        Call(DataType::Handle(), Op::Get("tl.distributed.context"), {}));
    return Call(op->dtype, entry.primitive, args, op->annotations, op->span);
  }

  static PrimExpr LowerLocalWait(const CallNode *op) {
    const auto &args = op->args;
    ICHECK(op->dtype.is_void());
    ICHECK_EQ(args.size(), 2U);
    const auto *addr = args[0].as<CallNode>();
    ICHECK(addr && addr->op.same_as(builtin::address_of()) &&
           addr->args.size() == 1);
    const auto *load = addr->args[0].as<BufferLoadNode>();
    ICHECK(load && (load->dtype == DataType::UInt(32) ||
                    load->dtype == DataType::UInt(64)))
        << "Expected a uint32 counter or uint64 epoch";
    return Call(op->dtype, ascend_ubmem_wait_until_local_impl(), args,
                op->annotations, op->span);
  }

  Stage stage_;
};

tvm::transform::Pass MakeCommPass(Stage stage, const char *name) {
  auto pass_func = [stage](PrimFunc f, const IRModule &, const PassContext &) {
    CommLowerer lowerer(stage);
    Stmt body = lowerer(f->body);
    if (!body.same_as(f->body)) {
      f.CopyOnWrite()->body = std::move(body);
    }
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, name, {});
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tl.transform.AscendExpandTeamOps",
           []() {
             return MakeCommPass(Stage::kExpandTeam, "tl.AscendExpandTeamOps");
           })
      .def("tl.transform.AscendLowerComm",
           []() {
             return MakeCommPass(Stage::kLowerComm, "tl.AscendLowerComm");
           })
      .def("tl.transform.AscendLowerUBMem", []() {
        return MakeCommPass(Stage::kLowerUBMem, "tl.AscendLowerUBMem");
      });
}

} // namespace transform
} // namespace tl
} // namespace tvm
