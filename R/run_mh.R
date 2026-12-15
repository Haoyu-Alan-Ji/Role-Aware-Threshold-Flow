# Run from the package root, e.g. Rscript R/run_mh.R baseline 400
# Uses the saved training rows in their original order. No new split is drawn.
# Each coordinate proposal recomputes the full hard-DSS posterior.
read_design <- function(setting, seed) {
  real <- setting %in% c("boston", "gse32448")
  settings <- c("baseline", "rho025", "rho050", "rho075", "poisson",
                "logistic_raw_scale", "weak_signal", "low_snr", "p_gt_n")
  if (!(real || setting %in% settings) ||
      !seed %in% (if (real) 400L else 400:409)) {
    stop("Unknown setting or seed.")
  }
  directory <- file.path("data", if (real) "real" else "simulation",
                         setting, paste0("seed_", seed))
  meta <- read.csv(file.path(directory, "metadata.csv"), stringsAsFactors = FALSE)
  input <- file.path(directory, "train.csv")
  train <- read.csv(input, check.names = FALSE, stringsAsFactors = FALSE)
  family <- switch(setting, poisson = "poisson", logistic_raw_scale = "logistic",
                   gse32448 = "logistic", "gaussian")
  stopifnot(nrow(meta) == 1L, meta$setting == setting, meta$seed == seed,
            meta$family == family, nrow(train) == meta$n_train,
            identical(names(train), c("y", paste0("x", seq_len(meta$p)))),
            all(is.finite(as.matrix(train))))
  if (family == "gaussian") stopifnot(is.finite(meta$sigma2), meta$sigma2 > 0)
  if (family == "logistic") stopifnot(all(train$y %in% 0:1))
  if (family == "poisson") stopifnot(all(train$y >= 0 & train$y == floor(train$y)))
  list(X = as.matrix(train[, -1, drop = FALSE]), y = train$y,
       meta = meta, train_md5 = unname(tools::md5sum(input)))
}

new_chain <- function(
  initial_state,
  log_post,
  proposal_scale
) {
  list(
    state = initial_state,
    log_post = log_post(initial_state),
    proposal_sd = rep(
      proposal_scale,
      length(initial_state)
    ),
    accept_total = integer(length(initial_state)),
    adapt_accept = integer(length(initial_state)),
    adapt_count = 0L,
    runtime_s = 0
  )
}

run_chain <- function(
  chain,
  log_post,
  n_iter,
  warmup,
  chain_id,
  adapt_every = 100L,
  target_accept = 0.44,
  print_every = 5000L
) {
  d <- length(chain$state)
  p <- (d - 1L) %/% 2L
  draws <- matrix(0, nrow = n_iter - warmup, ncol = p)
  t0 <- proc.time()[["elapsed"]]

  for (iter in seq_len(n_iter)) {
    accepted <- integer(d)

    for (k in seq_len(d)) {
      proposal <- chain$state

      proposal[k] <- rnorm(
        1L,
        mean = chain$state[k],
        sd = chain$proposal_sd[k]
      )

      proposal_log_post <- log_post(proposal)

      if (
        is.finite(proposal_log_post) &&
        log(runif(1L)) <
          proposal_log_post - chain$log_post
      ) {
        chain$state <- proposal
        chain$log_post <- proposal_log_post
        accepted[k] <- 1L
      }
    }

    chain$accept_total <-
      chain$accept_total + accepted

    if (iter <= warmup) {
      chain$adapt_accept <-
        chain$adapt_accept + accepted

      chain$adapt_count <-
        chain$adapt_count + 1L

      if (iter %% adapt_every == 0L) {
        acceptance_rate <-
          chain$adapt_accept / chain$adapt_count

        step <-
          0.5 / sqrt(iter / adapt_every)

        chain$proposal_sd <-
          chain$proposal_sd *
          exp(
            step *
              (acceptance_rate - target_accept)
          )

        chain$proposal_sd <- pmin(
          pmax(chain$proposal_sd, 1e-4),
          2
        )

        chain$adapt_accept[] <- 0L
        chain$adapt_count <- 0L
      }
    }

    if (iter > warmup) {
      b <- chain$state
      draws[iter - warmup, ] <- b[seq_len(p)] * (b[p + seq_len(p)] > b[d])
    }

    if (
      iter %% print_every == 0L ||
      iter == n_iter
    ) {
      cat(
        "[mh] chain", chain_id,
        "iteration", iter,
        "acceptance",
        round(
          mean(chain$accept_total / iter),
          3
        ),
        "\n"
      )
    }
  }

  chain$draws <- draws
  chain$runtime_s <-
    proc.time()[["elapsed"]] - t0

  chain
}

posterior_target <- function(dat) {
  p <- ncol(dat$X)
  d <- 2L * p + 1L
  family <- dat$meta$family
  sigma2 <- dat$meta$sigma2
  y <- dat$y
  if (family == "poisson") poisson_constant <- sum(lgamma(y + 1))

  # The magnitude U, activation V and shared threshold tau each have standard normal priors.
  if (family == "gaussian") {
    n_train <- length(y)
    return(function(b) {
      U <- b[seq_len(p)]
      V <- b[p + seq_len(p)]
      tau <- b[2L * p + 1L]
      beta <- U * as.numeric(V > tau)
      mu <- as.numeric(dat$X %*% beta)
      -0.5 * (
        sum((y - mu)^2) / sigma2 +
        n_train * log(2 * pi * sigma2) +
        sum(b^2) +
        d * log(2 * pi)
      )
    })
  }
  function(b) {
    U <- b[seq_len(p)]
    V <- b[p + seq_len(p)]
    tau <- b[2L * p + 1L]
    beta <- U * as.numeric(V > tau)
    eta <- as.numeric(dat$X %*% beta)
    ll <- switch(family,
      poisson = sum(y * eta - exp(eta)) - poisson_constant,
      logistic = sum(y * eta - pmax(eta, 0) - log1p(exp(-abs(eta))))
    )
    ll - 0.5 * (sum(b^2) + d * log(2 * pi))
  }
}

run_mh <- function(setting, seed) {
  dat <- read_design(setting, seed)
  p <- dat$meta$p
  d <- 2L * p + 1L
  n_chains <- 8L
  n_iter <- 50000L
  warmup <- 10000L
  proposal_scale <- 0.10
  log_post <- posterior_target(dat)

  # This independent MH export is separate from the archived posterior scores.
  # Keep all 320,000 post-warmup draws. Export a balanced 5,000-draw view
  # separately for scoring, taking 625 equally spaced sweeps from each chain.
  keep <- seq.int(64L, n_iter - warmup, by = 64L)
  score_draws <- matrix(0, nrow = 5000L, ncol = p)
  colnames(score_draws) <- paste0("b", seq_len(p) - 1L)
  destination <- file.path("data", "reference", setting, paste0("seed_", seed))
  dir.create(destination, recursive = TRUE, showWarnings = FALSE)
  files <- c("all_beta_draws.csv.gz", "mcmc_beta_draws.csv.gz",
             "mh_chain_summary.csv", "mh_runtime_summary.csv", "reference.csv")
  stage <- file.path(destination, ".writing")
  if (!dir.create(stage, showWarnings = FALSE)) {
    stop("Cannot reserve ", stage, ". Check for another run or interrupted write.")
  }
  stream <- NULL
  on.exit({
    if (!is.null(stream)) close(stream)
    unlink(stage, recursive = TRUE)
  })
  if (any(file.exists(file.path(destination, files)))) {
    stop("Reference files already exist in ", destination, ". Use a fresh copy to rerun.")
  }
  stream <- gzfile(file.path(stage, "all_beta_draws.csv.gz"), "wt")
  summaries <- vector("list", n_chains)

  total_runtime_s <- 0
  for (chain_id in seq_len(n_chains)) {
    started <- proc.time()[["elapsed"]]
    chain_seed <- seed + 100000L * chain_id
    set.seed(chain_seed)
    initial <- new_chain(rnorm(d), log_post, proposal_scale)
    chain <- run_chain(initial, log_post, n_iter, warmup, chain_id)
    # Count initialization and sampling, excluding the optional file exports.
    total_runtime_s <- total_runtime_s + (proc.time()[["elapsed"]] - started)
    colnames(chain$draws) <- colnames(score_draws)
    target <- (chain_id - 1L) * length(keep) + seq_along(keep)
    score_draws[target, ] <- chain$draws[keep, , drop = FALSE]
    block <- cbind(chain = chain_id, iteration = seq.int(warmup + 1L, n_iter),
                   chain$draws)
    write.table(block, stream, sep = ",", row.names = FALSE, quote = FALSE,
                col.names = chain_id == 1L)
    summaries[[chain_id]] <- data.frame(
      chain = chain_id, chain_seed = chain_seed, n_iter = n_iter, warmup = warmup,
      postwarmup = n_iter - warmup, mean_acceptance = mean(chain$accept_total / n_iter),
      mean_proposal_sd = mean(chain$proposal_sd), runtime_s = chain$runtime_s
    )
    rm(chain, block)
  }
  close(stream)
  stream <- NULL
  stopifnot(n_chains * length(keep) == nrow(score_draws), all(is.finite(score_draws)))
  scores_path <- file.path(stage, "mcmc_beta_draws.csv.gz")
  con <- gzfile(scores_path, "wt")
  tryCatch(write.csv(cbind(draw_id = 0:4999, score_draws), con, row.names = FALSE),
           finally = close(con))
  summary <- do.call(rbind, summaries)
  write.csv(summary, file.path(stage, "mh_chain_summary.csv"), row.names = FALSE)
  fit_s <- sum(summary$runtime_s)
  write.csv(data.frame(setting = setting, seed = seed, n_chains = n_chains,
                       mh_runtime_s = fit_s, overhead_runtime_s = total_runtime_s - fit_s,
                       total_runtime_s = total_runtime_s, mh_fit_8way_s = fit_s / n_chains,
                       mh_total_8way_s = total_runtime_s / n_chains),
            file.path(stage, "mh_runtime_summary.csv"), row.names = FALSE)
  descriptor <- data.frame(
    setting = setting, seed = seed, p = p, n_train = dat$meta$n_train,
    family = dat$meta$family, sigma2 = dat$meta$sigma2,
    n_chains = n_chains, iterations_per_chain = n_iter, burnin_per_chain = warmup,
    selection_stride = 64L, draws = nrow(score_draws), train_md5 = dat$train_md5,
    draws_md5 = unname(tools::md5sum(scores_path))
  )
  write.csv(descriptor, file.path(stage, "reference.csv"), row.names = FALSE)

  # Publish the descriptor last so the reader can recognize complete output.
  for (name in files) {
    if (!file.rename(file.path(stage, name), file.path(destination, name))) {
      stop("Could not publish ", name)
    }
  }
  message("Saved MH draws in ", destination)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 2L) stop("Usage: Rscript R/run_mh.R SETTING SEED")
  run_mh(args[[1]], as.integer(args[[2]]))
}
