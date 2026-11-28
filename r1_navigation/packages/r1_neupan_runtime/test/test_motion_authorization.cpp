#include <fstream>
#include <gtest/gtest.h>
#include "r1_neupan_runtime/motion_authorization.hpp"
using namespace r1_neupan_runtime;
namespace {
Json context()
{
  return {{"authority_boot_id", "authority-a"}, {"controller_boot_id", "controller-a"},
    {"navigation_attempt_id", "attempt-a"}, {"worker_boot_id", "worker-a"},
    {"worker_generation", 7}, {"path_version", 1}, {"goal_version", 0}};
}
Json health(double now = 100., int sequence = 1)
{
  return {{"schema", kHealthSchema}, {"planner_state", "ready"}, {"planner_failed_request_id", -1}, {"boot_id", "worker-a"}, {"sequence", sequence},
    {"worker_generation", 7}, {"navigation_attempt_id", "attempt-a"},
    {"state", "RUNNING"}, {"monotonic", now}, {"fault_id", nullptr}, {"fault_code", nullptr}};
}
Json source(double now = 100., int sequence = 1)
{
  auto j = context();
  j.update(Json{{"schema", kSourceSchema}, {"request_id", sequence}, {"cycle_id", sequence},
    {"scan_counter", sequence}, {"finite", true}, {"scan_receive_monotonic", now - .1},
    {"request_dispatched_monotonic", now - .08}, {"worker_solve_end_monotonic", now - .02},
    {"planner_result_monotonic", now}, {"command", {{"linear_x", .1}, {"angular_z", .2}}}});
  return j;
}
Json grant(const char * state = "PREPARE", double now = 100., int sequence = 1)
{
  auto j = context();
  j.update(Json{{"schema", kGrantSchema}, {"guard_boot_id", "guard-a"}, {"grant_id", "grant-a"},
    {"sequence", sequence}, {"state", state}, {"monotonic", now}});
  return j;
}
class Gate : public ::testing::Test {
public:
  MotionAuthorization gate{"guard-a"};
  void prepared() {gate.health(health(),100.); gate.source(source(),100.); gate.authorization(grant(),100.);}
  void armed() {prepared(); gate.authorization(grant("COMMIT",100.,2),100.);}
};
Json trajectorySource() {
 auto j=source();j["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1},{.2,0.},{.25,0.}}}};return j;
}
Json continuationProof(bool valid=true) {
 auto j=context();j.update(Json{{"schema",kTrajectoryProofSchema},{"parent_request_id",1},{"parent_cycle_id",1},
 {"parent_scan_counter",1},{"sequence",1},{"scan_counter",2},{"plan_started_monotonic",100.},
 {"scan_receive_monotonic",100.52},{"pose_receive_monotonic",100.52},
 {"validation_started_monotonic",100.53},{"validated_monotonic",100.54},
 {"published_monotonic",100.55},{"valid",valid},{"command",{{"linear_x",.2},{"angular_z",0.}}}});return j;
}
TEST(ContinuationAuthorization, FreshProofContinuesAndNewWallRevokes) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 EXPECT_EQ(gate.evaluate(100.56).reason,"planner_result_stale");
 // The rejection above records staleness but does not retire the attempt.
 gate.continuation(continuationProof(),100.56);
 ASSERT_TRUE(gate.evaluate(100.56).allowed);
 ASSERT_TRUE(gate.continuationAction(100.56).has_value());
 EXPECT_DOUBLE_EQ(gate.continuationAction(100.56)->at(0),.2);
 auto deny=continuationProof(false);deny["sequence"]=2;deny["scan_counter"]=3;
 deny["scan_receive_monotonic"]=100.57;deny["pose_receive_monotonic"]=100.57;
 deny["validation_started_monotonic"]=100.58;deny["validated_monotonic"]=100.59;
 deny["published_monotonic"]=100.60;gate.continuation(deny,100.61);
 EXPECT_FALSE(gate.evaluate(100.61).allowed);EXPECT_FALSE(gate.continuationAction(100.61));
}
TEST(ContinuationAuthorization, NewWallRevokesEvenIfOriginalSourceIsStillFresh) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 auto deny=continuationProof(false);deny["scan_receive_monotonic"]=100.31;
 deny["pose_receive_monotonic"]=100.31;deny["validation_started_monotonic"]=100.32;
 deny["validated_monotonic"]=100.33;deny["published_monotonic"]=100.34;
 gate.continuation(deny,100.35);EXPECT_FALSE(gate.evaluate(100.35).allowed);
 // Only a new source may replace the original; an unrelated proof cannot.
}
TEST(ContinuationAuthorization, DelayedShorterProofEndsFreshSourceFallback) {
 AuthorizationConfig config;config.continuation_enabled=true;config.source_timeout=.70;
 MotionAuthorization gate("guard-a",config);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);
 gate.authorization(grant(),100.);gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 auto earlier=continuationProof();
 earlier["scan_receive_monotonic"]=100.31;earlier["pose_receive_monotonic"]=100.31;
 earlier["validation_started_monotonic"]=100.32;earlier["validated_monotonic"]=100.33;
 earlier["published_monotonic"]=100.34;
 earlier["command"]={{"linear_x",.15},{"angular_z",-.1}};
 gate.continuation(earlier,100.35);
 auto shorter=earlier;
 shorter["sequence"]=2;shorter["scan_counter"]=3;
 shorter["scan_receive_monotonic"]=100.36;shorter["pose_receive_monotonic"]=100.36;
 shorter["validation_started_monotonic"]=100.37;shorter["validated_monotonic"]=100.38;
 shorter["published_monotonic"]=100.51;shorter["phase_valid_until"]=100.50;
 ASSERT_TRUE(gate.evaluate(100.49).allowed);
 gate.continuation(shorter,100.52);
 EXPECT_FALSE(gate.evaluate(100.52).allowed);
 EXPECT_EQ(gate.sourceEvidenceState(100.52),"trajectory_phase_expired");
 EXPECT_FALSE(gate.continuationAcknowledgedAction(100.52,2));
 gate.source(source(100.57,4),100.57);
 EXPECT_TRUE(gate.evaluate(100.57).allowed);
}
TEST(ContinuationAuthorization, OlderSolveCannotOverwriteMoreRecentWallObservation) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 gate.source(source(100.56,2),100.56);  // its input was at 100.46, older than scan 100.52
 ASSERT_TRUE(gate.latestSource());EXPECT_EQ(gate.latestSource()->request,1);
 auto deny=continuationProof(false);deny["sequence"]=2;deny["scan_counter"]=3;
 deny["scan_receive_monotonic"]=100.57;deny["pose_receive_monotonic"]=100.57;
 deny["validation_started_monotonic"]=100.58;deny["validated_monotonic"]=100.59;
 deny["published_monotonic"]=100.60;gate.continuation(deny,100.61);
 gate.source(source(100.65,3),100.65);  // input 100.55 predates the new wall
 EXPECT_EQ(gate.latestSource()->request,1);EXPECT_FALSE(gate.evaluate(100.65).allowed);
 gate.source(source(100.70,4),100.70);  // input 100.60 sees the new wall
 EXPECT_EQ(gate.latestSource()->request,4);EXPECT_TRUE(gate.evaluate(100.70).allowed);
}
TEST(ContinuationAuthorization, OlderSolveIsPromotedOnlyAfterNewSceneValidation) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);ASSERT_TRUE(gate.evaluate(100.56).allowed);
 auto next=source(100.56,2);next["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1},{.2,0.}}}};
 gate.source(next,100.56);ASSERT_EQ(gate.latestSource()->request,1);
 EXPECT_EQ(gate.activeTrajectoryRequest(),1);
 EXPECT_EQ(gate.pendingTrajectoryRequest(),2);
 EXPECT_STREQ(gate.sourceEvidenceState(100.56),"trajectory_verified");
 auto malformed=continuationProof();malformed["parent_request_id"]="not-an-integer";
 EXPECT_NO_THROW(gate.continuation(malformed,100.57));EXPECT_FALSE(gate.faulted());
 auto proof=continuationProof();proof["parent_request_id"]=2;proof["parent_cycle_id"]=2;
 proof["parent_scan_counter"]=2;proof["scan_counter"]=3;proof["plan_started_monotonic"]=100.56;
 proof["scan_receive_monotonic"]=100.59;proof["pose_receive_monotonic"]=100.59;
 proof["validation_started_monotonic"]=100.60;proof["validated_monotonic"]=100.61;
 proof["published_monotonic"]=100.62;proof["command"]={{"linear_x",.1},{"angular_z",.2}};
 gate.continuation(proof,100.63);ASSERT_EQ(gate.latestSource()->request,2);
 EXPECT_EQ(gate.activeTrajectoryRequest(),2);
 EXPECT_EQ(gate.pendingTrajectoryRequest(),0);
 ASSERT_TRUE(gate.evaluate(100.63).allowed);ASSERT_TRUE(gate.continuationAction(100.63));
 EXPECT_DOUBLE_EQ(gate.continuationAction(100.63)->at(0),.1);
}
TEST(ContinuationAuthorization, InvalidPendingPlanRevokesOldContinuation) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto next=source(100.56,2);next["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1}}}};
 gate.source(next,100.56);ASSERT_EQ(gate.latestSource()->request,1);
 auto proof=continuationProof(false);proof["parent_request_id"]=2;proof["parent_cycle_id"]=2;
 proof["parent_scan_counter"]=2;proof["scan_counter"]=3;proof["plan_started_monotonic"]=100.56;
 proof["scan_receive_monotonic"]=100.59;proof["pose_receive_monotonic"]=100.59;
 proof["validation_started_monotonic"]=100.60;proof["validated_monotonic"]=100.61;
 proof["published_monotonic"]=100.62;gate.continuation(proof,100.63);
 ASSERT_EQ(gate.latestSource()->request,1);EXPECT_FALSE(gate.evaluate(100.63).allowed);
}
TEST(ContinuationAuthorization, InvalidPendingPlanKeepsCurrentTrackVerifiedOnSameScan) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto next=source(100.56,2);next["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1}}}};
 gate.source(next,100.56);ASSERT_EQ(gate.pendingTrajectoryRequest(),2);

 auto current=continuationProof();current["sequence"]=2;current["scan_counter"]=3;
 current["scan_receive_monotonic"]=100.59;current["pose_receive_monotonic"]=100.59;
 current["validation_started_monotonic"]=100.60;current["validated_monotonic"]=100.61;
 current["published_monotonic"]=100.62;gate.continuation(current,100.63);
 auto rejected=current;rejected["valid"]=false;rejected["sequence"]=1;
 rejected["parent_request_id"]=2;rejected["parent_cycle_id"]=2;
 rejected["parent_scan_counter"]=2;rejected["plan_started_monotonic"]=100.56;
 rejected.erase("command");
 gate.continuation(rejected,100.64);
 ASSERT_EQ(gate.pendingTrajectoryRequest(),0);ASSERT_EQ(gate.latestSource()->request,1);
 ASSERT_TRUE(gate.continuationAction(100.64));EXPECT_TRUE(gate.evaluate(100.64).allowed);
}
TEST(ContinuationAuthorization, DisabledOrCancelledNeverAllowsProof) {
 MotionAuthorization gate("guard-a");gate.health(health(),100.);gate.source(trajectorySource(),100.);
 gate.authorization(grant(),100.);gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.55,2),100.55);gate.authorization(grant("COMMIT",100.55,3),100.55);
 gate.continuation(continuationProof(),100.56);EXPECT_FALSE(gate.evaluate(100.56).allowed);
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization cancelled("guard-a",c);
 cancelled.health(health(),100.);cancelled.source(trajectorySource(),100.);cancelled.authorization(grant(),100.);
 cancelled.authorization(grant("COMMIT",100.,2),100.);cancelled.authorization(grant("REVOKE",100.1,3),100.1);
 cancelled.continuation(continuationProof(),100.56);EXPECT_FALSE(cancelled.continuationAction(100.56));
}
TEST(ContinuationAuthorization, ProofCannotReplaceWorkerHeartbeat) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);gate.authorization(grant("COMMIT",100.4,3),100.4);
 gate.continuation(continuationProof(),100.56);
 EXPECT_EQ(gate.evaluate(100.56).reason,"worker_health_stale");
}
TEST(ContinuationAuthorization, RouteHandoverKeepsFreshProofAndNewWallRevokes) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto next=grant("PREPARE",100.56,5);next["path_version"]=2;next["goal_version"]=1;next["grant_id"]="grant-b";
 gate.authorization(next,100.56);
 EXPECT_EQ(gate.evaluate(100.57).state,"ROUTE_HANDOVER");
 ASSERT_TRUE(gate.handoverAction(100.57));EXPECT_DOUBLE_EQ(gate.handoverAction(100.57)->at(0),.2);
 EXPECT_TRUE(gate.handoverMatchesOldCommand(.2,0.,100.56,100.57));
 EXPECT_FALSE(gate.handoverMatchesOldCommand(.9,0.,100.56,100.57));
 auto deny=continuationProof(false);deny["sequence"]=2;deny["scan_counter"]=3;
 deny["scan_receive_monotonic"]=100.57;deny["pose_receive_monotonic"]=100.57;
 deny["validation_started_monotonic"]=100.58;deny["validated_monotonic"]=100.59;
 deny["published_monotonic"]=100.60;gate.continuation(deny,100.61);
 EXPECT_FALSE(gate.handoverAction(100.61));EXPECT_FALSE(gate.evaluate(100.61).allowed);
}
TEST(ContinuationAuthorization, RouteResultOlderThanOldRouteProofMustBeRevalidated) {
 AuthorizationConfig c;c.continuation_enabled=true;c.source_timeout=.1;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto next=grant("PREPARE",100.56,5);next["path_version"]=2;next["goal_version"]=1;next["grant_id"]="grant-b";
 gate.authorization(next,100.56);
 auto candidate=source(100.56,2);candidate["path_version"]=2;candidate["goal_version"]=1;
 candidate["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1},{.2,0.}}}};
 gate.source(candidate,100.56);EXPECT_FALSE(gate.latestSource());
 auto proof=continuationProof();proof["path_version"]=2;proof["goal_version"]=1;
 proof["parent_request_id"]=2;proof["parent_cycle_id"]=2;proof["parent_scan_counter"]=2;
 proof["scan_counter"]=3;proof["plan_started_monotonic"]=100.56;
 proof["scan_receive_monotonic"]=100.59;proof["pose_receive_monotonic"]=100.59;
 proof["validation_started_monotonic"]=100.60;proof["validated_monotonic"]=100.61;
 proof["published_monotonic"]=100.62;proof["command"]={{"linear_x",.1},{"angular_z",.2}};
 gate.continuation(proof,100.63);ASSERT_TRUE(gate.latestSource());
 EXPECT_EQ(gate.latestSource()->request,2);EXPECT_EQ(gate.evaluate(100.63).state,"ROUTE_HANDOVER");
 EXPECT_FALSE(gate.handoverNewSourceFresh(100.70));
 ASSERT_TRUE(gate.handoverNewAction(100.70));
 EXPECT_TRUE(gate.handoverMatchesNewCommand(.1,.2,100.69,100.70));
 // A newer scan had already revalidated request 2. A replacement computed
 // from an older observation must wait for its own proof, even in PREPARE.
 auto late=source(100.68,3);late["path_version"]=2;late["goal_version"]=1;
 late["trajectory"]=candidate["trajectory"];
 gate.source(late,100.70);
 ASSERT_TRUE(gate.latestSource());
 EXPECT_EQ(gate.latestSource()->request,2);
 EXPECT_EQ(gate.pendingTrajectoryRequest(),3);
 EXPECT_TRUE(gate.handoverMatchesNewCommand(.1,.2,100.69,100.70));
 auto commit=next;commit["state"]="COMMIT";commit["sequence"]=6;commit["monotonic"]=100.70;
 gate.authorization(commit,100.70);EXPECT_TRUE(gate.evaluate(100.70).allowed);
 ASSERT_TRUE(gate.continuationAction(100.70));
}
TEST(ContinuationAuthorization, OldRouteDenialCannotOverrideNewerRouteObservation) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto next=grant("PREPARE",100.56,5);next["path_version"]=2;next["goal_version"]=1;next["grant_id"]="grant-b";
 gate.authorization(next,100.56);
 auto candidate=source(100.71,4);candidate["path_version"]=2;candidate["goal_version"]=1;
 candidate["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1}}}};
 gate.source(candidate,100.71);ASSERT_TRUE(gate.latestSource());
 auto old=continuationProof(false);old["sequence"]=2;old["scan_counter"]=3;
 old["scan_receive_monotonic"]=100.57;old["pose_receive_monotonic"]=100.57;
 old["validation_started_monotonic"]=100.58;old["validated_monotonic"]=100.59;
 old["published_monotonic"]=100.60;gate.continuation(old,100.72);
 EXPECT_TRUE(gate.handoverFresh(100.72));ASSERT_TRUE(gate.latestSource());
 EXPECT_EQ(gate.latestSource()->request,4);
}
TEST(ContinuationAuthorization, PendingOldRoutePlanCanBeProvedAfterRevision) {
 AuthorizationConfig c;c.continuation_enabled=true;MotionAuthorization gate("guard-a",c);
 gate.health(health(),100.);gate.source(trajectorySource(),100.);gate.authorization(grant(),100.);
 gate.authorization(grant("COMMIT",100.,2),100.);
 gate.health(health(100.3,2),100.3);gate.authorization(grant("COMMIT",100.3,3),100.3);
 gate.health(health(100.55,3),100.55);gate.authorization(grant("COMMIT",100.55,4),100.55);
 gate.continuation(continuationProof(),100.56);
 auto candidate=source(100.56,2);
 candidate["trajectory"]={{"step_sec",.25},{"controls",{{.1,.2},{.15,-.1},{.2,0.}}}};
 gate.source(candidate,100.56);ASSERT_EQ(gate.latestSource()->request,1);
 auto next=grant("PREPARE",100.57,5);next["path_version"]=2;next["goal_version"]=1;next["grant_id"]="grant-b";
 gate.authorization(next,100.57);ASSERT_EQ(gate.handoverSource()->request,1);
 auto proof=continuationProof();proof["parent_request_id"]=2;proof["parent_cycle_id"]=2;
 proof["parent_scan_counter"]=2;proof["scan_counter"]=3;proof["plan_started_monotonic"]=100.56;
 proof["scan_receive_monotonic"]=100.59;proof["pose_receive_monotonic"]=100.59;
 proof["validation_started_monotonic"]=100.60;proof["validated_monotonic"]=100.61;
 proof["published_monotonic"]=100.62;proof["command"]={{"linear_x",.1},{"angular_z",.2}};
 gate.continuation(proof,100.63);ASSERT_TRUE(gate.handoverSource());
 EXPECT_EQ(gate.handoverSource()->request,2);ASSERT_TRUE(gate.handoverAction(100.63));
 EXPECT_EQ(gate.evaluate(100.63).state,"ROUTE_HANDOVER");
 EXPECT_TRUE(gate.handoverMatchesOldCommand(.2,0.,100.62,100.63)); // previous certified control
 auto deny=proof;deny["valid"]=false;deny["sequence"]=2;deny["scan_counter"]=4;
 deny["scan_receive_monotonic"]=100.64;deny["pose_receive_monotonic"]=100.64;
 deny["validation_started_monotonic"]=100.65;deny["validated_monotonic"]=100.66;
 deny["published_monotonic"]=100.67;gate.continuation(deny,100.68);
 EXPECT_FALSE(gate.handoverMatchesOldCommand(.2,0.,100.62,100.68));
 auto recovered=proof;recovered["sequence"]=3;recovered["scan_counter"]=5;
 recovered["scan_receive_monotonic"]=100.69;recovered["pose_receive_monotonic"]=100.69;
 recovered["validation_started_monotonic"]=100.70;recovered["validated_monotonic"]=100.71;
 recovered["published_monotonic"]=100.72;gate.continuation(recovered,100.73);
 ASSERT_TRUE(gate.handoverAction(100.73));
 EXPECT_FALSE(gate.handoverMatchesOldCommand(.2,0.,100.62,100.73));
}
TEST_F(Gate, StartupIsDisarmedAndHealthySourceAloneNeverArms) {
  EXPECT_FALSE(gate.evaluate(100.).fault);
  gate.health(health(),100.); gate.source(source(),100.);
  EXPECT_FALSE(gate.evaluate(100.).allowed);
}
TEST_F(Gate, PrepareRequiresCommitAndCommitCannotPrecedePrepare) {
  gate.health(health(),100.); gate.source(source(),100.);
  gate.authorization(grant("COMMIT"),100.);
  EXPECT_EQ(gate.evaluate(100.).state,"DISARMED");
  gate.authorization(grant(),100.);
  EXPECT_EQ(gate.evaluate(100.).state,"PREPARED");
  gate.authorization(grant("COMMIT",100.,2),100.);
  EXPECT_TRUE(gate.evaluate(100.).allowed);
}
TEST_F(Gate, FatalWinsOverFreshCachedSourceAndNeverClears) {
  armed(); auto j=health(100.01,2); j["state"]="FAULT_LATCHED";
  j["fault_id"]="fault-a"; j["fault_code"]="worker_response_failure";
  gate.health(j,100.01);
  gate.health(health(100.02,3),100.02); gate.source(source(100.02,2),100.02);
  gate.authorization(grant("COMMIT",100.02,3),100.02);
  EXPECT_EQ(gate.evaluate(100.02).reason,"worker_fault_latched");
}
TEST_F(Gate, HealthContinuesButSourceStalesDespiteCommandHeartbeats) {
  armed(); gate.health(health(100.3,2),100.3);
  gate.authorization(grant("COMMIT",100.3,3),100.3);
  gate.health(health(100.55,3),100.55);
  gate.authorization(grant("COMMIT",100.55,4),100.55);
  EXPECT_EQ(gate.evaluate(100.55).state,"SOURCE_STALE_HOLD");
  gate.source(source(100.56,2),100.56);
  EXPECT_TRUE(gate.evaluate(100.56).allowed);
}
TEST_F(Gate, ExactDuplicatesAndRelayDoNotRefreshSource) {
  armed(); auto j=source(); j["relay_sequence"]=500; j["relay_publish_monotonic"]=100.55;
  gate.health(health(100.3,2),100.3);
  gate.authorization(grant("COMMIT",100.3,3),100.3);
  gate.source(j,100.55); gate.health(health(100.55,3),100.55);
  gate.authorization(grant("COMMIT",100.55,4),100.55);
  EXPECT_EQ(gate.evaluate(100.55).reason,"planner_result_stale");
}
TEST_F(Gate, DuplicateIdentityWithChangedCommandIsFatal) {
  armed(); auto j=source(); j["command"]["linear_x"]=.15; gate.source(j,100.01);
  EXPECT_EQ(gate.evaluate(100.01).reason,"duplicate_command_mismatch");
}
TEST_F(Gate, DuplicateIdentityWithChangedTimestampIsFatal) {
  armed(); auto j=source(); j["planner_result_monotonic"]=100.01; gate.source(j,100.01);
  EXPECT_TRUE(gate.evaluate(100.01).fault);
}
TEST_F(Gate, GenerationChangeAndLateOldGenerationCannotRestoreMotion) {
  armed(); auto j=source(100.01,2); j["worker_generation"]=8; gate.source(j,100.01);
  gate.source(source(100.02,3),100.02);
  EXPECT_EQ(gate.evaluate(100.02).reason,"unauthorized_worker_generation");
}
TEST_F(Gate, HealthBootChangeIsFatalAfterPreparation) {
  prepared(); auto j=health(100.01,2); j["boot_id"]="worker-b"; gate.health(j,100.01);
  EXPECT_TRUE(gate.evaluate(100.01).fault);
}
TEST_F(Gate, RecentAdvancingSourceBridgesBriefHealthHeartbeatGap) {
  armed();
  gate.authorization(grant("COMMIT",100.4,3),100.4);
  gate.source(source(100.4,2),100.4);
  gate.authorization(grant("COMMIT",100.55,4),100.55);
  EXPECT_TRUE(gate.evaluate(100.55).allowed);
  gate.source(source(100.8,3),100.8);
  gate.authorization(grant("COMMIT",100.8,5),100.8);
  EXPECT_TRUE(gate.evaluate(100.8).allowed);
  gate.source(source(101.01,4),101.01);
  EXPECT_EQ(gate.evaluate(101.01).reason,"worker_health_stale");
}
TEST_F(Gate, DuplicateSourceCannotBridgeMissingHealth) {
  armed();
  gate.authorization(grant("COMMIT",100.4,3),100.4);
  gate.source(source(),100.4);
  gate.authorization(grant("COMMIT",100.55,4),100.55);
  EXPECT_EQ(gate.evaluate(100.55).reason,"worker_health_stale");
}
TEST_F(Gate, HealthGapHoldsThenSameWorkerAndFreshSourceRecover) {
  armed();gate.authorization(grant("COMMIT",100.3,3),100.3);
  gate.authorization(grant("COMMIT",100.51,4),100.51);
  EXPECT_EQ(gate.evaluate(100.51).reason,"worker_health_stale");
  EXPECT_FALSE(gate.faulted());
  gate.health(health(100.52,2),100.52);
  EXPECT_FALSE(gate.evaluate(100.52).allowed); // old source is still stale
  gate.source(source(100.53,2),100.53);
  EXPECT_TRUE(gate.evaluate(100.53).allowed);
}
TEST_F(Gate, AuthorityTimeoutIsIndependentOfHealthyWorkerAndSource) {
  armed(); gate.health(health(100.4,2),100.4); gate.source(source(100.4,2),100.4);
  EXPECT_EQ(gate.evaluate(100.51).reason,"navigation_authority_stale");
}
TEST_F(Gate, RevocationIsPermanentEvenBeforePrepare) {
  gate.authorization(grant("REVOKE"),100.);
  gate.health(health(),100.); gate.source(source(),100.);
  gate.authorization(grant("PREPARE",100.,2),100.);
  gate.authorization(grant("COMMIT",100.,3),100.);
  EXPECT_FALSE(gate.evaluate(100.).allowed);
  EXPECT_FALSE(gate.evaluate(100.).fault);
}
TEST_F(Gate, LateMessagesOfRetiredAttemptDoNotPoisonNewAttempt) {
  armed(); gate.authorization(grant("REVOKE",100.01,3),100.01);
  auto h=health(100.02,2); h["navigation_attempt_id"]="attempt-b"; gate.health(h,100.02);
  auto g=grant("PREPARE",100.02,4); g["navigation_attempt_id"]="attempt-b"; g["grant_id"]="grant-b";
  gate.authorization(g,100.02);
  gate.source(source(100.03,2),100.03);
  auto s=source(100.03,2); s["navigation_attempt_id"]="attempt-b"; gate.source(s,100.03);
  g["state"]="COMMIT"; g["sequence"]=5; g["monotonic"]=100.03; gate.authorization(g,100.03);
  EXPECT_TRUE(gate.evaluate(100.03).allowed);
}
TEST_F(Gate, FreshGuardBootRejectsResidualGrant) {
  MotionAuthorization restarted("guard-b");
  restarted.health(health(),100.); restarted.source(source(),100.);
  restarted.authorization(grant(),100.); restarted.authorization(grant("COMMIT",100.,2),100.);
  EXPECT_EQ(restarted.evaluate(100.).state,"DISARMED");
}
TEST_F(Gate, OldInputCannotBeLaunderedByNewPublication) {
  prepared(); auto s=source(100.1,2); s["scan_receive_monotonic"]=98.; gate.source(s,100.1);
  gate.authorization(grant("COMMIT",100.1,2),100.1);
  EXPECT_FALSE(gate.evaluate(100.1).allowed);
}
TEST_F(Gate, UnknownProtocolAndMalformedInputDuringExecutionLatch) {
  armed(); auto s=source(100.01,2); s["schema"]="v_unknown"; gate.source(s,100.01);
  EXPECT_EQ(gate.evaluate(100.01).reason,"invalid_planner_source");
}
TEST_F(Gate, MalformedIdleInputDoesNotCreatePermanentFaultOrAuthorization) {
  gate.health(Json::object(),100.); gate.source(Json::object(),100.);
  EXPECT_FALSE(gate.evaluate(100.).fault); EXPECT_FALSE(gate.evaluate(100.).allowed);
  prepared(); EXPECT_EQ(gate.evaluate(100.).state,"PREPARED");
}
TEST_F(Gate, ReplayedHealthAndAuthorityDoNotRefreshLease) {
  armed(); gate.health(health(),100.4); gate.authorization(grant("COMMIT",100.,2),100.4);
  EXPECT_TRUE(gate.evaluate(100.51).fault);
}
TEST_F(Gate, SameSequenceDifferentHealthCannotRefreshOrClearFault) {
  armed(); auto h=health(); h["monotonic"]=100.01; gate.health(h,100.01);
  EXPECT_TRUE(gate.evaluate(100.01).fault);
}
TEST_F(Gate, RouteRevisionPreservesAttemptButRequiresNewPrepareSourceCommit) {
  armed(); auto h=health(100.1,2); gate.health(h,100.1);
  auto g=grant("PREPARE",100.1,3); g["path_version"]=2; g["goal_version"]=1; g["grant_id"]="route-b";
  gate.authorization(g,100.1); EXPECT_EQ(gate.evaluate(100.1).state,"ROUTE_HANDOVER");
  gate.source(source(100.1,2),100.1); EXPECT_EQ(gate.evaluate(100.1).state,"ROUTE_HANDOVER");
  auto s=source(100.12,3); s["path_version"]=2; s["goal_version"]=1; gate.source(s,100.12);
  EXPECT_EQ(gate.evaluate(100.12).state,"ROUTE_HANDOVER");
  g["state"]="COMMIT";g["sequence"]=4;g["monotonic"]=100.12;gate.authorization(g,100.12);
  EXPECT_TRUE(gate.evaluate(100.12).allowed);
}
TEST_F(Gate, SameAttemptRoutePrepareKeepsOriginalSourceOnlyWithinItsValidity) {
  armed();
  gate.health(health(100.1,2),100.1);
  auto g=grant("PREPARE",100.1,3);g["path_version"]=2;g["goal_version"]=1;g["grant_id"]="route-b";
  gate.authorization(g,100.1);
  auto held=gate.evaluate(100.1);
  EXPECT_TRUE(held.allowed);EXPECT_EQ(held.state,"ROUTE_HANDOVER");
  gate.health(health(100.4,3),100.4);g["sequence"]=4;g["monotonic"]=100.4;gate.authorization(g,100.4);
  EXPECT_TRUE(gate.evaluate(100.4).allowed);
  gate.health(health(100.55,4),100.55);g["sequence"]=5;g["monotonic"]=100.55;gate.authorization(g,100.55);
  EXPECT_FALSE(gate.evaluate(100.55).allowed);
}
TEST_F(Gate, SeamlessCommitRequiresFreshMatchingTargetAndRawCommand) {
  armed();gate.health(health(100.1,2),100.1);
  auto g=grant("PREPARE",100.1,3);g["path_version"]=2;g["goal_version"]=1;g["grant_id"]="route-b";
  gate.authorization(g,100.1);
  auto n=source(100.11,2);n["path_version"]=2;n["goal_version"]=1;gate.source(n,100.11);
  EXPECT_TRUE(gate.handoverMatchesNewCommand(.1,.2,100.11,100.11));
  EXPECT_FALSE(gate.handoverMatchesNewCommand(.11,.2,100.11,100.11));
  n=source(100.12,3);n["path_version"]=2;n["goal_version"]=1;n["command"]["angular_z"]=.21;
  gate.source(n,100.12);
  EXPECT_TRUE(gate.handoverMatchesNewCommand(.1,.21,100.12,100.12));
  EXPECT_FALSE(gate.handoverMatchesNewCommand(.1,.21,100.11,100.12));
  EXPECT_FALSE(gate.handoverMatchesNewCommand(.1,.2,100.51,100.51));
}
TEST_F(Gate, NewRouteCannotReuseOldRequestOrScanIdentity) {
  armed();gate.health(health(100.1,2),100.1);
  auto g=grant("PREPARE",100.1,3);g["path_version"]=2;g["goal_version"]=1;g["grant_id"]="route-b";
  gate.authorization(g,100.1);
  auto stale=source(100.11,1);stale["path_version"]=2;stale["goal_version"]=1;
  gate.source(stale,100.11);
  EXPECT_FALSE(gate.latestSource().has_value());
  EXPECT_FALSE(gate.handoverMatchesNewCommand(.1,.2,100.11,100.11));
}
TEST_F(Gate, FailedSolveInvalidatesOldHandoverEvenIfNewSourceIsFresh) {
  armed();gate.health(health(100.1,2),100.1);
  auto g=grant("PREPARE",100.1,3);g["path_version"]=2;g["goal_version"]=1;g["grant_id"]="route-b";
  gate.authorization(g,100.1);ASSERT_TRUE(gate.evaluate(100.1).allowed);
  auto n=source(100.11,2);n["path_version"]=2;n["goal_version"]=1;gate.source(n,100.11);
  auto h=health(100.12,3);h["planner_failed_request_id"]=1;gate.health(h,100.12);
  EXPECT_FALSE(gate.handoverFresh(100.12));
  EXPECT_FALSE(gate.evaluate(100.12).allowed);
}
TEST_F(Gate, RevokeDuringRouteHandoverNeverRestoresOldCommand) {
  armed();gate.health(health(100.1,2),100.1);
  auto g=grant("PREPARE",100.1,3);g["path_version"]=2;g["goal_version"]=1;g["grant_id"]="route-b";
  gate.authorization(g,100.1);ASSERT_TRUE(gate.evaluate(100.1).allowed);
  g["state"]="REVOKE";g["sequence"]=4;gate.authorization(g,100.1);
  EXPECT_FALSE(gate.evaluate(100.1).allowed);
  gate.source(source(100.11,2),100.11);EXPECT_FALSE(gate.evaluate(100.11).allowed);
}
TEST_F(Gate, NullAttemptHealthNeverAuthorizes) {
  auto h=health(); h["navigation_attempt_id"]=nullptr; gate.health(h,100.);
  gate.source(source(),100.);gate.authorization(grant(),100.);
  EXPECT_EQ(gate.evaluate(100.).state,"DISARMED");
}
TEST_F(Gate, StrictNumbersRejectBoolFloatOverflowAndNonfinite) {
  for(const auto & v: {Json(true),Json(1.0),Json("1"),Json(std::uint64_t(-1))}) {
    auto s=source();s["request_id"]=v;EXPECT_THROW(parseSource(s,100.),std::exception);
  }
  auto s=source();s["command"]["linear_x"]=std::numeric_limits<double>::infinity();
  EXPECT_THROW(parseSource(s,100.),std::exception);
  s=source();s["worker_solve_end_monotonic"]=101.;EXPECT_THROW(parseSource(s,100.),std::exception);
}
TEST_F(Gate, InvalidConfigurationRejected) {
  AuthorizationConfig c;c.source_timeout=std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(MotionAuthorization("boot",c),std::invalid_argument);
}
TEST_F(Gate, RecoveryDeadlineCannotBeExtendedByDuplicateOrLateFreshSource) {
  armed(); gate.health(health(100.3,2),100.3);
  gate.authorization(grant("COMMIT",100.3,3),100.3);
  gate.health(health(100.55,3),100.55);
  gate.authorization(grant("COMMIT",100.55,4),100.55);
  EXPECT_EQ(gate.evaluate(100.55).state,"SOURCE_STALE_HOLD");
  gate.source(source(),100.6);
  for (int i=1; i<=20; ++i) {
    const double now=100.55+i*.25;
    gate.health(health(now,3+i),now);
    gate.authorization(grant("COMMIT",now,4+i),now);
    gate.evaluate(now);
  }
  gate.health(health(105.6,24),105.6);
  gate.authorization(grant("COMMIT",105.6,25),105.6);
  gate.source(source(105.6,2),105.6);
  EXPECT_EQ(gate.evaluate(105.6).reason,"planner_result_recovery_timeout");
  EXPECT_EQ(gate.evaluate(105.6).state,"TASK_FAILED");
  EXPECT_FALSE(gate.faulted());
  gate.authorization(grant("REVOKE",105.6,26),105.6);
  EXPECT_EQ(gate.evaluate(105.6).state,"DISARMED");
  auto h=health(105.61,25); h["navigation_attempt_id"]="attempt-b"; gate.health(h,105.61);
  auto fresh=source(105.61,3); fresh["navigation_attempt_id"]="attempt-b";
  gate.source(fresh,105.61);
  auto next=grant("PREPARE",105.61,27); next["navigation_attempt_id"]="attempt-b"; next["grant_id"]="grant-b";
  gate.authorization(next,105.61);
  EXPECT_EQ(gate.evaluate(105.61).state,"PREPARED");
  next["state"]="COMMIT";next["sequence"]=28;gate.authorization(next,105.61);
  EXPECT_TRUE(gate.evaluate(105.61).allowed);
  auto late=grant("PREPARE",105.62,29); gate.authorization(late,105.62);
  EXPECT_TRUE(gate.evaluate(105.62).allowed);
}
TEST_F(Gate, LongHealthLossRetiresAttemptWithoutPermanentProcessFault) {
  armed();
  for (int i=1;i<=24;++i) {
    const double now=100.+i*.25;
    gate.authorization(grant("COMMIT",now,i+2),now);
    gate.evaluate(now);
  }
  EXPECT_FALSE(gate.faulted());
  EXPECT_EQ(gate.evaluate(106.).reason,"planner_result_recovery_timeout");
  gate.health(health(106.,2),106.);
  EXPECT_FALSE(gate.evaluate(106.).allowed); // retired attempt cannot revive
}
TEST_F(Gate, ANewAttemptCanStartAfterHealthRecoveryAndOldAttemptRevocation) {
  armed();
  for (int i=1;i<=24;++i) {
    const double now=100.+i*.25;
    gate.authorization(grant("COMMIT",now,i+2),now);
    gate.evaluate(now);
  }
  EXPECT_EQ(gate.evaluate(106.).reason,"planner_result_recovery_timeout");
  gate.authorization(grant("REVOKE",106.,27),106.);
  auto h=health(106.01,2);h["navigation_attempt_id"]="attempt-b";gate.health(h,106.01);
  auto p=grant("PREPARE",106.01,28);p["navigation_attempt_id"]="attempt-b";p["grant_id"]="grant-b";
  gate.authorization(p,106.01);
  auto fresh=source(106.02,2);fresh["navigation_attempt_id"]="attempt-b";gate.source(fresh,106.02);
  p["state"]="COMMIT";p["sequence"]=29;p["monotonic"]=106.02;gate.authorization(p,106.02);
  EXPECT_FALSE(gate.faulted());EXPECT_TRUE(gate.evaluate(106.02).allowed);
}
TEST_F(Gate, StartupPreparationDoesNotConsumeActiveRecoveryDeadline) {
  gate.health(health(),100.); gate.authorization(grant(),100.);
  EXPECT_EQ(gate.evaluate(100.).state,"SOURCE_STALE_HOLD");
  for (int i=1; i<=40; ++i) {
    const double now=100.+i*.25;
    gate.health(health(now,i+1),now);
    gate.authorization(grant("PREPARE",now,i+1),now);
    EXPECT_FALSE(gate.evaluate(now).fault);
  }
  gate.source(source(110.,1),110.);
  gate.authorization(grant("COMMIT",110.,42),110.);
  EXPECT_TRUE(gate.evaluate(110.).allowed);
}
TEST_F(Gate, FatalBeforePrepareRequiresNewWorkerBootAndCannotBeClearedByRunning) {
  auto h=health(); h["state"]="FAULT_LATCHED";h["fault_id"]="fatal-a";h["fault_code"]="worker_crash";
  gate.health(h,100.);gate.health(health(100.01,2),100.01);
  gate.source(source(100.01,1),100.01);gate.authorization(grant("PREPARE",100.01,1),100.01);
  EXPECT_EQ(gate.evaluate(100.01).state,"DISARMED");
}
TEST_F(Gate, TimestampRegressionFutureAndNonfiniteNeverReviveCachedSource) {
  armed();auto s=source(100.01,2);s["planner_result_monotonic"]=99.;
  gate.source(s,100.01);EXPECT_TRUE(gate.evaluate(100.01).fault);
}
TEST_F(Gate, RequestCycleAndScanEachRequireStrictProgression) {
  for(const auto * field : {"request_id","cycle_id","scan_counter"}) {
    MotionAuthorization g("guard-a");g.health(health(),100.);g.source(source(),100.);
    g.authorization(grant(),100.);g.authorization(grant("COMMIT",100.,2),100.);
    auto s=source(100.01,2);s[field]=1;g.source(s,100.01);
    EXPECT_EQ(g.evaluate(100.01).reason,"source_identity_regressed");
  }
}
TEST_F(Gate, DelayedRevokeStillRetiresAttempt) {
  armed();gate.authorization(grant("REVOKE",99.,3),100.1);
  gate.authorization(grant("PREPARE",100.1,4),100.1);
  EXPECT_EQ(gate.evaluate(100.1).state,"DISARMED");
}
TEST_F(Gate, WrongGuardBootAndUnrecognizedOldProtocolCannotAuthorize) {
  gate.health(health(),100.);gate.source(source(),100.);
  auto g=grant();g["guard_boot_id"]="old-guard";gate.authorization(g,100.);
  EXPECT_FALSE(gate.evaluate(100.).allowed);
  g=grant();g["schema"]="old-protocol";gate.authorization(g,100.);
  EXPECT_FALSE(gate.evaluate(100.).allowed);
}
TEST_F(Gate, AuthorityRestartCannotIssueNewGrantAfterAdmittedAttempt) {
  armed();auto g=grant("COMMIT",100.01,3);g["authority_boot_id"]="authority-b";
  gate.authorization(g,100.01);EXPECT_EQ(gate.evaluate(100.01).reason,"authority_instance_changed");
}
TEST_F(Gate, LateAuthorityHeartbeatCannotReviveExpiredGrantBeforeTimerTick) {
  armed();gate.health(health(100.4,2),100.4);gate.source(source(100.4,2),100.4);
  gate.authorization(grant("COMMIT",100.51,3),100.51);
  EXPECT_EQ(gate.evaluate(100.51).reason,"navigation_authority_stale");
}
TEST_F(Gate, SameWorkerCanRecoverAfterHealthGapBeforeTimerTick) {
  armed();gate.authorization(grant("COMMIT",100.4,3),100.4);
  gate.health(health(100.51,2),100.51);
  EXPECT_FALSE(gate.evaluate(100.51).allowed); // source still expired
  gate.source(source(100.51,2),100.51);
  EXPECT_TRUE(gate.evaluate(100.51).allowed);
}
TEST_F(Gate, BootIdsDifferAcrossNewInstances) {
  EXPECT_NE(newBootId(),newBootId());
}
}  // namespace

TEST(SourceProtocolVectors, PythonProducerAndCppConsumerShareStrictContract) {
  std::ifstream file(R1_SOURCE_VECTORS_PATH);
  ASSERT_TRUE(file.good());
  const auto vectors = Json::parse(file);
  ASSERT_GE(vectors.size(), 15u);
  for (const auto & row : vectors) {
    SCOPED_TRACE(row.at("name").get<std::string>());
    if (row.at("valid").get<bool>()) {
      EXPECT_NO_THROW(parseSource(row.at("source"), row.at("received").get<double>()));
    } else {
      EXPECT_THROW(parseSource(row.at("source"), row.at("received").get<double>()), std::exception);
    }
  }
}

TEST_F(Gate, RecoverableFailureKeepsOnlyOriginalFreshSource) {
  armed();ASSERT_TRUE(gate.evaluate(100.).allowed);
  auto failed = health(100.01,2);
  failed["planner_state"]="retry";failed["planner_failed_request_id"]=2;
  gate.health(failed,100.01);
  EXPECT_TRUE(gate.evaluate(100.01).allowed);EXPECT_FALSE(gate.faulted());
  EXPECT_EQ(gate.evaluate(100.01).reason,"planner_retry_previous_fresh_source");
  auto ready=health(100.02,3);ready["planner_failed_request_id"]=2;
  gate.health(ready,100.02);
  EXPECT_TRUE(gate.evaluate(100.02).allowed);
  gate.source(source(100.03,3),100.03);
  EXPECT_TRUE(gate.evaluate(100.03).allowed);EXPECT_FALSE(gate.faulted());
}
TEST_F(Gate, RecoverableFailureCannotRenewAnExpiredSourceOrBypassExhaustion) {
  armed();auto failed=health(100.01,2);failed["planner_state"]="retry";
  failed["planner_failed_request_id"]=2;gate.health(failed,100.01);
  EXPECT_TRUE(gate.evaluate(100.01).allowed);
  gate.health(health(100.51,3),100.51);gate.authorization(grant("COMMIT",100.51,3),100.51);
  EXPECT_FALSE(gate.evaluate(100.51).allowed);
  MotionAuthorization exhausted("guard-a");exhausted.health(health(),100.);
  exhausted.source(source(),100.);exhausted.authorization(grant(),100.);
  exhausted.authorization(grant("COMMIT",100.,2),100.);
  auto h=health(100.01,2);h["planner_state"]="exhausted";h["planner_failed_request_id"]=2;
  exhausted.health(h,100.01);EXPECT_FALSE(exhausted.evaluate(100.01).allowed);
}

TEST(ContinuationAuthorization, CandidateObstacleConflictPreservesClearOldRouteForRestore) {
  AuthorizationConfig c;
  c.continuation_enabled = true;
  MotionAuthorization gate("guard-a", c);
  gate.health(health(), 100.);
  gate.source(trajectorySource(), 100.);
  gate.authorization(grant(), 100.);
  gate.authorization(grant("COMMIT", 100., 2), 100.);
  gate.health(health(100.3, 2), 100.3);
  gate.authorization(grant("COMMIT", 100.3, 3), 100.3);
  gate.health(health(100.55, 3), 100.55);
  gate.authorization(grant("COMMIT", 100.55, 4), 100.55);
  gate.continuation(continuationProof(), 100.56);

  auto next = grant("PREPARE", 100.56, 5);
  next["path_version"] = 2;
  next["goal_version"] = 1;
  next["grant_id"] = "grant-b";
  gate.authorization(next, 100.56);
  auto candidate = source(100.56, 2);
  candidate["path_version"] = 2;
  candidate["goal_version"] = 1;
  candidate["trajectory"] = {{"step_sec", .25}, {"controls", {{.1, .2}, {.15, -.1}, {.2, 0.}}}};
  gate.source(candidate, 100.56);

  // Old route is still clear on scan 3 while candidate route 2 fails revalidation.
  auto clear_old = continuationProof();
  clear_old["sequence"] = 2;
  clear_old["scan_counter"] = 3;
  clear_old["scan_receive_monotonic"] = 100.57;
  clear_old["pose_receive_monotonic"] = 100.57;
  clear_old["validation_started_monotonic"] = 100.58;
  clear_old["validated_monotonic"] = 100.59;
  clear_old["published_monotonic"] = 100.60;
  gate.continuation(clear_old, 100.61);

  auto deny_cand = continuationProof(false);
  deny_cand["path_version"] = 2;
  deny_cand["goal_version"] = 1;
  deny_cand["parent_request_id"] = 2;
  deny_cand["parent_cycle_id"] = 2;
  deny_cand["parent_scan_counter"] = 2;
  deny_cand["scan_counter"] = 3;
  deny_cand["plan_started_monotonic"] = 100.56;
  deny_cand["scan_receive_monotonic"] = 100.59;
  deny_cand["pose_receive_monotonic"] = 100.59;
  deny_cand["validation_started_monotonic"] = 100.60;
  deny_cand["validated_monotonic"] = 100.61;
  deny_cand["published_monotonic"] = 100.62;
  gate.continuation(deny_cand, 100.63);
  EXPECT_TRUE(gate.continuationRejected());
  EXPECT_FALSE(gate.handoverRejected());
  EXPECT_TRUE(gate.handoverFresh(100.63));
  EXPECT_EQ(gate.evaluate(100.63).state, "ROUTE_HANDOVER");
  ASSERT_TRUE(gate.handoverAction(100.63));

  // Subsequent restore PREPARE withdraws the conflicting candidate cleanly.
  auto restore = grant("PREPARE", 100.65, 6);
  restore["path_version"] = 3;
  restore["goal_version"] = 2;
  restore["grant_id"] = "grant-c";
  gate.authorization(restore, 100.65);
  EXPECT_FALSE(gate.continuationRejected());
  EXPECT_TRUE(gate.handoverFresh(100.65));
}

TEST(ContinuationAuthorization, RoutineOldRouteTickDoesNotDemoteCertifiedHandoverNewSource) {
  AuthorizationConfig c;
  c.continuation_enabled = true;
  MotionAuthorization gate("guard-a", c);
  gate.health(health(), 100.);
  gate.source(trajectorySource(), 100.);
  gate.authorization(grant(), 100.);
  gate.authorization(grant("COMMIT", 100., 2), 100.);
  gate.health(health(100.3, 2), 100.3);
  gate.authorization(grant("COMMIT", 100.3, 3), 100.3);
  gate.health(health(100.55, 3), 100.55);
  gate.authorization(grant("COMMIT", 100.55, 4), 100.55);
  gate.continuation(continuationProof(), 100.56);

  auto next = grant("PREPARE", 100.56, 5);
  next["path_version"] = 2;
  next["goal_version"] = 1;
  next["grant_id"] = "grant-b";
  gate.authorization(next, 100.56);

  auto cand = source(100.56, 2);
  cand["path_version"] = 2;
  cand["goal_version"] = 1;
  cand["trajectory"] = {{"step_sec", .25}, {"controls", {{.1, .2}, {.15, -.1}, {.2, 0.}}}};
  gate.source(cand, 100.56);

  auto proof_new = continuationProof();
  proof_new["path_version"] = 2;
  proof_new["goal_version"] = 1;
  proof_new["parent_request_id"] = 2;
  proof_new["parent_cycle_id"] = 2;
  proof_new["parent_scan_counter"] = 2;
  proof_new["scan_counter"] = 3;
  proof_new["plan_started_monotonic"] = 100.56;
  proof_new["scan_receive_monotonic"] = 100.59;
  proof_new["pose_receive_monotonic"] = 100.59;
  proof_new["validation_started_monotonic"] = 100.60;
  proof_new["validated_monotonic"] = 100.61;
  proof_new["published_monotonic"] = 100.62;
  proof_new["command"] = {{"linear_x", .1}, {"angular_z", .2}};
  gate.continuation(proof_new, 100.63);
  ASSERT_EQ(gate.handoverNewParent(100.63), 2);

  // Newer solve 3 queued for path 2 while clear old-route proof ticks on scan 4.
  auto newer = cand;
  newer["request_id"] = 3;
  newer["cycle_id"] = 3;
  newer["scan_counter"] = 2;
  newer["worker_solve_end_monotonic"] = 100.62;
  newer["planner_result_monotonic"] = 100.64;
  gate.source(newer, 100.64);
  EXPECT_EQ(gate.pendingTrajectoryRequest(), 3);

  auto clear_old = continuationProof();
  clear_old["sequence"] = 2;
  clear_old["scan_counter"] = 4;
  clear_old["scan_receive_monotonic"] = 100.65;
  clear_old["pose_receive_monotonic"] = 100.65;
  clear_old["validation_started_monotonic"] = 100.66;
  clear_old["validated_monotonic"] = 100.67;
  clear_old["published_monotonic"] = 100.68;
  gate.continuation(clear_old, 100.69);

  // Certified new-route source 2 and newer queued solve 3 must both survive intact.
  EXPECT_EQ(gate.handoverNewParent(100.69), 2);
  EXPECT_EQ(gate.pendingTrajectoryRequest(), 3);
}
