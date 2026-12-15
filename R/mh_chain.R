# One unthinned MH segment. Arguments are supplied by Python/mh_diagnostics.py.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 13L, .Platform$endian == "little")
dyn.load(args[1])
n <- as.integer(args[3]); p <- as.integer(args[4])
family <- as.integer(args[5]); sigma2 <- as.double(args[6]); seed <- as.integer(args[7])
start <- as.integer(args[8]); length_chunk <- as.integer(args[9])
stopifnot(family %in% 0:2, n > 0L, p > 0L, length_chunk > 0L, start %% 100L == 0L,
          length_chunk %% 100L == 0L, family != 0L || (is.finite(sigma2) && sigma2 > 0))
con <- file(args[2], "rb")
X <- matrix(readBin(con, "double", n*p, endian="little"), n, p)
y <- readBin(con, "double", n, endian="little")
stopifnot(length(y) == n, !anyNA(X), !anyNA(y), length(readBin(con, "raw", 1)) == 0)
close(con)
d <- 2L*p+1L
if (start == 0L) {
  set.seed(seed)
  b <- rnorm(d)
  proposal_sd <- rep(0.10, d)
} else {
  old <- readRDS(args[10])
  stopifnot(old$iteration == start, old$seed == seed, length(old$b) == d,
            length(old$proposal_sd) == d)
  b <- old$b
  proposal_sd <- old$proposal_sd
  assign(".Random.seed", old$rng, envir=.GlobalEnv)
}
begun <- proc.time()
result <- .Call("run_segment", X, y, b, proposal_sd, family, sigma2, args[11],
                start, length_chunk)
spent <- proc.time() - begun
state <- list(seed=seed, iteration=start+length_chunk, b=result[[1L]],
              proposal_sd=result[[2L]], rng=.Random.seed, accepted=result[[3L]])
saveRDS(state, args[12])
write.csv(data.frame(start=start, end=start+length_chunk, seed=seed,
                     proposals=as.double(length_chunk)*d, accepted=sum(result[[3L]]),
                     kernel_wall_s=unname(spent["elapsed"]),
                     kernel_cpu_s=unname(spent["user.self"]+spent["sys.self"]),
                     R_version=R.version.string), args[13], row.names=FALSE)
