//! Checks that functions whose DataFusion implementation returns an unsigned integer come back
//! with the signed type Spark uses. Spark has no unsigned integer types, and PySpark fails to
//! read such a column (`UNSUPPORTED_DATA_TYPE_FOR_ARROW_CONVERSION`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::physical_plan::collect;
use spark_connect_datafusion::resolver::config::ResolverConfig;
use spark_connect_datafusion::resolver::resolve_and_execute_plan;
use spark_connect_datafusion::session_manager::{SessionManager, SessionManagerOptions};
use spark_connect_datafusion::spark::connect::expression::{ExprType, ExpressionString, Window};
use spark_connect_datafusion::spark::connect::{Expression, Project, Relation, Sql, relation};
use spark_connect_datafusion::spec;

const VALUES: &str = "VALUES ('a', 1, 1.0D), ('a', 2, 2.0D), ('b', 3, 3.0D) AS t(k, v, d)";

/// Runs `SELECT <expr> AS c FROM VALUES ...` like the server's `SqlCommand` handler and returns
/// the type of `c` in the plan schema and in the produced batches.
async fn result_type(expr: &str) -> (DataType, DataType) {
    let manager = SessionManager::new(SessionManagerOptions::default());
    let ctx = manager
        .get_or_create_session_context("result-types".to_string(), "test".to_string())
        .await
        .unwrap();
    let relation = Relation {
        common: None,
        rel_type: Some(relation::RelType::Sql(Sql {
            query: format!("SELECT {expr} AS c FROM {VALUES}"),
            ..Default::default()
        })),
    };
    let plan = spec::Plan::try_from(relation).unwrap();
    let physical = resolve_and_execute_plan(&ctx, Arc::new(ResolverConfig::default()), plan)
        .await
        .unwrap_or_else(|e| panic!("{expr}: {e}"));
    let planned = physical.schema().field(0).data_type().clone();
    let batches = collect(physical, ctx.task_ctx())
        .await
        .unwrap_or_else(|e| panic!("{expr}: {e}"));
    let produced = batches[0].schema().field(0).data_type().clone();
    (planned, produced)
}

async fn assert_result_type(expr: &str, expected: DataType) {
    let (planned, produced) = result_type(expr).await;
    assert_eq!(planned, expected, "plan schema of {expr}");
    assert_eq!(produced, expected, "batch schema of {expr}");
}

#[tokio::test]
async fn ranking_window_functions_return_int() {
    for expr in [
        "row_number() OVER (PARTITION BY k ORDER BY v)",
        "rank() OVER (PARTITION BY k ORDER BY v)",
        "dense_rank() OVER (ORDER BY v)",
        "ntile(2) OVER (ORDER BY v)",
    ] {
        assert_result_type(expr, DataType::Int32).await;
    }
}

#[tokio::test]
async fn fractional_window_functions_stay_double() {
    for expr in [
        "percent_rank() OVER (ORDER BY v)",
        "cume_dist() OVER (ORDER BY v)",
    ] {
        assert_result_type(expr, DataType::Float64).await;
    }
}

#[tokio::test]
async fn unsigned_aggregates_return_bigint() {
    for expr in [
        "approx_count_distinct(v)",
        "regr_count(d, d)",
        "approx_count_distinct(v) OVER (PARTITION BY k)",
        "regr_count(d, d) OVER (PARTITION BY k)",
    ] {
        assert_result_type(expr, DataType::Int64).await;
    }
}

#[tokio::test]
async fn signed_results_are_unchanged() {
    assert_result_type("count(v)", DataType::Int64).await;
    assert_result_type("count(v) OVER (PARTITION BY k)", DataType::Int64).await;
    assert_result_type("sum(v) OVER (PARTITION BY k)", DataType::Int64).await;
    assert_result_type("max(v)", DataType::Int32).await;
}

/// Resolves `expr` as the window function of a Spark Connect `Window` expression, as
/// `Column.over` sends it, and returns the type of the result or the error message.
async fn connect_over(expr: &str) -> Result<DataType, String> {
    let sql = |rel_type| Relation {
        common: None,
        rel_type: Some(rel_type),
    };
    let expression = |expr_type| Expression {
        common: None,
        expr_type: Some(expr_type),
    };
    let input = sql(relation::RelType::Sql(Sql {
        query: format!("SELECT * FROM {VALUES}"),
        ..Default::default()
    }));
    let inner = expression(ExprType::ExpressionString(ExpressionString {
        expression: expr.to_string(),
    }));
    let window = expression(ExprType::Window(Box::new(Window {
        window_function: Some(Box::new(inner)),
        partition_spec: vec![],
        order_spec: vec![],
        frame_spec: None,
    })));
    let plan = sql(relation::RelType::Project(Box::new(Project {
        input: Some(Box::new(input)),
        expressions: vec![window],
    })));
    let manager = SessionManager::new(SessionManagerOptions::default());
    let ctx = manager
        .get_or_create_session_context("result-types".to_string(), "test".to_string())
        .await
        .unwrap();
    let plan = spec::Plan::try_from(plan).unwrap();
    resolve_and_execute_plan(&ctx, Arc::new(ResolverConfig::default()), plan)
        .await
        .map(|p| p.schema().field(0).data_type().clone())
        .map_err(|e| e.to_string())
}

#[tokio::test]
async fn connect_window_over_function() {
    assert_eq!(
        connect_over("approx_count_distinct(v)").await,
        Ok(DataType::Int64)
    );
    assert_eq!(connect_over("row_number()").await, Ok(DataType::Int32));
}

#[tokio::test]
async fn explicit_cast_is_not_a_window_function() {
    let mut accepted = vec![];
    for expr in [
        "CAST(sum(v) AS DOUBLE)",
        "CAST(count(v) AS STRING)",
        "positive(CAST(sum(v) AS DOUBLE))",
        "CAST(approx_count_distinct(v) AS DOUBLE)",
    ] {
        match connect_over(expr).await {
            Ok(t) => accepted.push(format!("{expr} -> {t}")),
            Err(e) => assert!(e.contains("not a window function"), "{expr}: {e}"),
        }
    }
    assert!(accepted.is_empty(), "accepted: {accepted:?}");
}

#[tokio::test]
async fn cast_after_over_is_kept() {
    assert_result_type(
        "CAST(sum(v) OVER (PARTITION BY k) AS DOUBLE)",
        DataType::Float64,
    )
    .await;
}
