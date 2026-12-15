# Diagnose one unthinned coordinate at a time, with a column per chain.
main <- function(args) {
  n_draw <- as.integer(args[1L])
  n_chain <- as.integer(args[2L])
  n_variable <- as.integer(args[3L])
  if (!requireNamespace("posterior", quietly = TRUE)) stop("R package posterior required")
  con <- file("stdin", open = "rb")
  on.exit(close(con))
  out <- vector("list", n_variable)
  for (i in seq_len(n_variable)) {
    buf <- readBin(con, "double", n_draw * n_chain, size = 8L, endian = "little")
    if (length(buf) != n_draw * n_chain || any(!is.finite(buf))) {
      stop(sprintf("Incomplete or nonfinite coordinate %d", i))
    }
    x <- matrix(buf, nrow = n_draw, ncol = n_chain)
    constant <- vapply(seq_len(n_chain), function(j) diff(range(x[, j])) == 0, logical(1L))
    out[[i]] <- data.frame(
      rhat = posterior::rhat(x),
      bulk_ess = posterior::ess_bulk(x),
      tail_ess = posterior::ess_tail(x),
      constant_chains = sum(constant),
      constant_pooled = all(constant) && diff(range(x[1L, ])) == 0
    )
  }
  if (length(readBin(con, "raw", n = 1L))) stop("Unexpected trailing bytes")
  ans <- do.call(rbind, out)
  ans$posterior_version <- as.character(utils::packageVersion("posterior"))
  utils::write.csv(ans, args[4L], row.names = FALSE, na = "")
}
main(commandArgs(trailingOnly = TRUE))
