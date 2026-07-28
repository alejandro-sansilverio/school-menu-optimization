# Executa a calibração irace do NSGA-II no nível DIÁRIO.
# Rode a partir da pasta irace/ com R no PATH ou via caminho absoluto do Rscript:
#   Rscript run_dia.R
# No Windows o alvo é o .bat; em Linux/macOS/WSL troque para "./target-runner".
library(irace)
s <- readScenario("scenario-dia.txt")
s$targetRunner <- if (.Platform$OS.type == "windows") "./target-runner.bat" else "./target-runner"
conf <- irace(scenario = s)
cat("\n=== MELHOR(ES) CONFIG(S) — DIA ===\n")
print(removeConfigurationsMetaData(conf))
saveRDS(conf, "./execucao/dia/melhores.rds")
write.csv(removeConfigurationsMetaData(conf), "./execucao/dia/melhores.csv", row.names = FALSE)
