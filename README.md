<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/banner-light.svg" />
  <img alt="PARALLEL CONVOLUTION — Neo-Pharaonic Cyber-Cartouche" src="./.github/assets/banner-dark.svg" width="100%" />
</picture>

<br />

![C++](https://img.shields.io/badge/C%2B%2B-HPC%20Compute-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=cplusplus)
![OpenMP](https://img.shields.io/badge/OpenMP-Shared%20Memory-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=linux)
![MPI](https://img.shields.io/badge/MPI-Distributed-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=gnubash)
[![Portfolio](https://img.shields.io/badge/Portfolio-bassel1000.github.io-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=google-chrome)](https://bassel1000.github.io/)

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/plaque-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/plaque-light.svg" />
  <img alt="High-performance C++ Gaussian blur image convolution accelerated across shared memory (OpenMP) and distributed memory (MPI)." src="./.github/assets/plaque-dark.svg" width="100%" />
</picture>

<p>
  <a href="#overview"><b>I · Overview</b></a> ·
  <a href="#features"><b>II · Features</b></a> ·
  <a href="#performance-comparison"><b>III · Performance</b></a> ·
  <a href="#how-it-works"><b>IV · How It Works</b></a> ·
  <a href="#usage-example"><b>V · Usage Example</b></a> ·
  <a href="#requirements"><b>VI · Requirements</b></a> ·
  <a href="#building"><b>VII · Building</b></a> ·
  <a href="#references"><b>VIII · References</b></a>
</p>

</div>

<br />

<a id="overview"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-overview-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-overview-light.svg" />
  <img alt="I · Overview" src="./.github/assets/sec-overview-dark.svg" width="100%" />
</picture>

This project demonstrates high-performance Gaussian blur convolution on images using a hybrid parallel approach combining **OpenMP** (shared memory, multi-core parallelism) and **MPI** (distributed memory, multi-node parallelism). The implementation is in C++ and leverages `stb_image` and `stb_image_write` for image I/O.

<br />

<a id="features"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-features-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-features-light.svg" />
  <img alt="II · Features" src="./.github/assets/sec-features-dark.svg" width="100%" />
</picture>

- Efficient Gaussian blur convolution
- Hybrid parallelism: **MPI** for distributing work across processes/nodes, **OpenMP** for accelerating inner loops on each process
- Scalable performance across cores and nodes

<br />

<a id="performance-comparison"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-performance-comparison-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-performance-comparison-light.svg" />
  <img alt="III · Performance Comparison" src="./.github/assets/sec-performance-comparison-dark.svg" width="100%" />
</picture>

The following execution times were measured for a standard image convolution task:

| Configuration                                     | Execution Time (Seconds) |
|---------------------------------------------------|-------------------------|
| Without OpenMP (serial)                           | 432.363                 |
| Without MPI (OpenMP only, 2 threads)              | 95.836                  |
| Hybrid (4 MPI processes × 2 OpenMP threads = 8 threads) | 82.6                    |

### Execution Time Comparison

![results_comparison](https://github.com/user-attachments/assets/89c16505-0b4a-4677-870b-381e1a15455c)

- **75% Faster with OpenMP**
- **8 Threads:** 4 MPI Processes × 2 OpenMP Threads

By combining OpenMP and MPI, the hybrid system achieves significant time savings and scalability, enabling efficient parallel image processing.

<br />

<a id="how-it-works"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-how-it-works-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-how-it-works-light.svg" />
  <img alt="IV · How It Works" src="./.github/assets/sec-how-it-works-dark.svg" width="100%" />
</picture>

- **OpenMP** accelerates the nested convolution loops within each MPI process.
- **MPI** distributes image chunks among processes and manages halo (border) communication.
- The hybrid approach results in both intra-node (multi-core) and inter-node (multi-process) acceleration.

<br />

<a id="usage-example"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-usage-example-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-usage-example-light.svg" />
  <img alt="V · Usage Example" src="./.github/assets/sec-usage-example-dark.svg" width="100%" />
</picture>

Set the number of OpenMP threads and run with MPI:

```bash
set OMP_NUM_THREADS=2
mpiexec -n 4 ./Parallel_Image_Convolution2.exe input.png output.png
```
- This launches 4 MPI processes, each using 2 OpenMP threads, for a total of 8 threads.

<br />

<a id="requirements"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-requirements-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-requirements-light.svg" />
  <img alt="VI · Requirements" src="./.github/assets/sec-requirements-dark.svg" width="100%" />
</picture>

- **OpenMP**: Enables multi-threading within each process ([Download Guide](https://www.openmp.org/resources/openmp-compilers-tools/))
- **MPI**: Enables multi-process distributed computation ([Download MPICH](https://www.mpich.org/downloads/) or [OpenMPI](https://www.open-mpi.org/software/))
- **stb_image.h**: Header-only image loader ([Download](https://github.com/nothings/stb/blob/master/stb_image.h))
- **stb_image_write.h**: Header-only image writer ([Download](https://github.com/nothings/stb/blob/master/stb_image_write.h))

Ensure that `stb_image.h` and `stb_image_write.h` are included in your project directory.

<br />

<a id="building"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-building-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-building-light.svg" />
  <img alt="VII · Building" src="./.github/assets/sec-building-dark.svg" width="100%" />
</picture>

1. Install an MPI implementation (e.g., MPICH or OpenMPI) and a C++ compiler supporting OpenMP.
2. Place `stb_image.h` and `stb_image_write.h` in your source directory.
3. Compile with MPI and OpenMP flags, e.g.:
   ```bash
   mpicxx -fopenmp -o Parallel_Image_Convolution2.exe main.cpp
   ```

<br />

<a id="references"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-references-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-references-light.svg" />
  <img alt="VIII · References" src="./.github/assets/sec-references-dark.svg" width="100%" />
</picture>

- [OpenMP Official Site](https://www.openmp.org/)
- [MPI Standard](https://www.mpi-forum.org/)
- [stb Image Library](https://github.com/nothings/stb)

---
Results are made on windows laptop running intel core i5-10300H with 4 cores and 8 threads.<br>
**Your results may vary depending on your CPU**

<br />

<div align="center">

<a href="https://bassel1000.github.io/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/footer-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./.github/assets/footer-light.svg" />
    <img alt="Crafted in Egypt · bassel1000.github.io" src="./.github/assets/footer-dark.svg" width="100%" />
  </picture>
</a>

</div>
