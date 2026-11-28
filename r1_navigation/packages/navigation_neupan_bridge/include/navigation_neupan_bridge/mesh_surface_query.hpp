// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>
#include <fcl/fcl.h>
#include <fcl/math/detail/project.h>

namespace navigation_neupan_bridge
{
// Mesh and point are expressed in one link's local coordinates. This answers
// It handles surface proximity and the interior of verified closed meshes;
// non-closed meshes intentionally make no inside/outside claim.
class MeshSurfaceQuery
{
public:
  MeshSurfaceQuery(const std::vector<fcl::Vector3d> & vertices,
    const std::vector<fcl::Triangle> & triangles, double tolerance,
    double cache_cell_size = 0.)
  : model_(std::make_shared<fcl::BVHModel<fcl::OBBRSSd>>()),
    probe_(std::make_shared<fcl::Sphered>(tolerance)), tolerance_(tolerance)
  {
    if (vertices.empty() || triangles.empty() || !std::isfinite(tolerance) || tolerance <= 0.) {
      throw std::invalid_argument("invalid_mesh_surface_query");
    }
    lower_ = vertices.front(); upper_ = vertices.front();
    for (const auto & p : vertices) {
      if (!p.allFinite()) {throw std::invalid_argument("nonfinite_mesh_vertex");}
      lower_ = lower_.cwiseMin(p); upper_ = upper_.cwiseMax(p);
    }
    for (const auto & t : triangles) {
      for (int i=0; i<3; ++i) {
        if (t[i] >= vertices.size()) {throw std::invalid_argument("invalid_mesh_triangle");}
      }
    }
    if (model_->beginModel(static_cast<int>(triangles.size()), static_cast<int>(vertices.size())) ||
      model_->addSubModel(vertices, triangles) || model_->endModel()) {
      throw std::runtime_error("mesh_bvh_build_failed");
    }
    closed_ = isClosed(vertices,triangles);
    // Collision against the exact triangles bounds the whole cell. Queries
    // in cells that intersect the tolerance boundary remain exact.
    if (cache_cell_size > 0. && cache_cell_size * std::sqrt(3.) < 2. * tolerance) {
      cache_cell_size_ = cache_cell_size;
      cache_origin_ = lower_ - fcl::Vector3d::Constant(tolerance);
      const double half_diagonal = .5 * std::sqrt(3.) * cache_cell_size_;
      inner_probe_ = std::make_shared<fcl::Sphered>(tolerance - half_diagonal);
      outer_probe_ = std::make_shared<fcl::Sphered>(tolerance + half_diagonal);
      for (int axis = 0; axis < 3; ++axis) {
        cache_dimensions_[axis] = static_cast<std::size_t>(
          std::floor((upper_[axis] + tolerance - cache_origin_[axis]) / cache_cell_size_)) + 1;
      }
      cache_.resize(cache_dimensions_[0] * cache_dimensions_[1] * cache_dimensions_[2]);
    }
  }

  bool hasClosedSurface() const {return closed_;}

  bool nearSurface(const fcl::Vector3d & point) const
  {
    if (!point.allFinite()) {return false;}
    if ((point.array() < (lower_.array()-tolerance_)).any() ||
      (point.array() > (upper_.array()+tolerance_)).any()) {return false;}
    if (!cache_.empty()) {
      const fcl::Vector3d index = (point - cache_origin_) / cache_cell_size_;
      const auto x = static_cast<std::size_t>(index.x());
      const auto y = static_cast<std::size_t>(index.y());
      const auto z = static_cast<std::size_t>(index.z());
      auto & cell = cache_[(z * cache_dimensions_[1] + y) * cache_dimensions_[0] + x];
      if (cell == Cell::Unseen) {
        const fcl::Vector3d center = cache_origin_ + cache_cell_size_ *
          fcl::Vector3d(x + .5, y + .5, z + .5);
        if (intersectsProbe(center, *inner_probe_)) {
          cell = Cell::Near;
        } else if (!intersectsProbe(center, *outer_probe_)) {
          cell = closed_ && insideClosedMesh(center) ? Cell::Near : Cell::Far;
        } else {
          cell = Cell::Boundary;
        }
      }
      if (cell != Cell::Boundary) {return cell == Cell::Near;}
    }
    return intersectsProbe(point, *probe_) || (closed_ && insideClosedMesh(point));
  }

private:
  bool intersectsProbe(const fcl::Vector3d & point, const fcl::Sphered & probe) const
  {
    if (!cache_.empty()) {
      return triangleWithin(0, point, probe.radius * probe.radius);
    }
    fcl::Transform3d pose = fcl::Transform3d::Identity();
    pose.translation() = point;
    fcl::CollisionRequestd request;
    fcl::CollisionResultd result;
    fcl::collide(model_.get(), fcl::Transform3d::Identity(), &probe, pose, request, result);
    return result.isCollision();
  }

  bool triangleWithin(int index, const fcl::Vector3d & point, double radius_sq) const
  {
    const auto & node = model_->getBV(index);
    const auto & box = node.bv.obb;
    const fcl::Vector3d local = box.axis.transpose() * (point - box.To);
    if ((local.cwiseAbs() - box.extent).cwiseMax(0.).squaredNorm() > radius_sq + 1.e-12) {
      return false;
    }
    if (!node.isLeaf()) {
      return triangleWithin(node.leftChild(), point, radius_sq) ||
             triangleWithin(node.rightChild(), point, radius_sq);
    }
    const auto & tri = model_->tri_indices[node.primitiveId()];
    const auto & a = model_->vertices[tri[0]];
    const auto & b = model_->vertices[tri[1]];
    const auto & c = model_->vertices[tri[2]];
    const auto distance = fcl::detail::Projectd::projectTriangle(a, b, c, point).sqr_distance;
    if (distance >= 0.) {return distance <= radius_sq;}
    // A degenerate CAD face is its longest segment, or a single point.
    const std::array<fcl::Vector3d, 3> vertices{a, b, c};
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      const fcl::Vector3d origin = vertices[i] - point;
      const fcl::Vector3d edge = vertices[(i + 1) % vertices.size()] - vertices[i];
      const double length_sq = edge.squaredNorm();
      const double u = length_sq > 0. ?
        std::clamp(-origin.dot(edge) / length_sq, 0., 1.) : 0.;
      if ((origin + u * edge).squaredNorm() <= radius_sq) {return true;}
    }
    return false;
  }

  using Key=std::array<std::int64_t,3>;
  using Edge=std::array<Key,2>;
  static bool isClosed(const std::vector<fcl::Vector3d> & vertices,
    const std::vector<fcl::Triangle> & triangles)
  {
    // STL meshes may repeat the coordinates at each triangle. Weld only for
    // topology checking, at 0.1 micrometre resolution; query geometry is intact.
    std::vector<Key> keys;keys.reserve(vertices.size());
    for (const auto & p:vertices) {
      if ((p.array().abs()>1000.).any()) {return false;}
      keys.push_back({static_cast<std::int64_t>(std::llround(p.x()*1e7)),
        static_cast<std::int64_t>(std::llround(p.y()*1e7)),
        static_cast<std::int64_t>(std::llround(p.z()*1e7))});
    }
    std::vector<Edge> edges;edges.reserve(triangles.size()*3);
    for (const auto & t:triangles) {
      // Duplicate-vertex triangles have zero surface area; retain them in the
      // original BVH but exclude them from the closed-topology edge count.
      if (keys[t[0]]==keys[t[1]] || keys[t[1]]==keys[t[2]] ||
        keys[t[2]]==keys[t[0]]) {continue;}
      for (int j=0;j<3;++j) {
        Key a=keys[t[j]],b=keys[t[(j+1)%3]];
        if (b<a) {std::swap(a,b);}
        edges.push_back({a,b});
      }
    }
    if (edges.empty()) {return false;}
    std::sort(edges.begin(),edges.end());
    for (std::size_t i=0;i<edges.size();) {
      std::size_t j=i+1;while (j<edges.size() && edges[j]==edges[i]) {++j;}
      if (j-i!=2) {return false;}
      i=j;
    }
    return true;
  }
  static bool rayIntersectsBox(const fcl::Vector3d & p,const fcl::Vector3d & d,
    const fcl::OBBd & box)
  {
    const fcl::Vector3d local=box.axis.transpose()*(p-box.To);
    const fcl::Vector3d direction=box.axis.transpose()*d;
    double low=0.,high=std::numeric_limits<double>::infinity();
    for (int i=0;i<3;++i) {
      if (std::abs(direction[i])<1e-12) {
        if (std::abs(local[i])>box.extent[i]+1e-10) {return false;}
        continue;
      }
      double a=(-box.extent[i]-1e-10-local[i])/direction[i];
      double b=(box.extent[i]+1e-10-local[i])/direction[i];
      if (a>b) {std::swap(a,b);}
      low=std::max(low,a);high=std::min(high,b);
      if (low>high) {return false;}
    }
    return true;
  }
  bool insideClosedMesh(const fcl::Vector3d & p) const
  {
    if (model_->getNumBVs()==0) {return false;}
    const fcl::Vector3d d=fcl::Vector3d(1.,.371,.529).normalized();
    std::vector<int> stack{0};std::vector<double> hits;
    while (!stack.empty()) {
      const int index=stack.back();stack.pop_back();
      const auto & node=model_->getBV(index);
      if (!rayIntersectsBox(p,d,node.bv.obb)) {continue;}
      if (!node.isLeaf()) {stack.push_back(node.leftChild());stack.push_back(node.rightChild());continue;}
      const auto & tri=model_->tri_indices[node.primitiveId()];
      const auto & a=model_->vertices[tri[0]];
      const auto edge1=model_->vertices[tri[1]]-a;
      const auto edge2=model_->vertices[tri[2]]-a;
      const auto h=d.cross(edge2);const double det=edge1.dot(h);
      if (std::abs(det)<1e-12) {continue;}
      const double inv=1./det;const auto rel=p-a;
      const double u=inv*rel.dot(h);
      if (u < -1e-10 || u > 1.+1e-10) {continue;}
      const auto q=rel.cross(edge1);const double v=inv*d.dot(q);
      if (v < -1e-10 || u+v > 1.+1e-10) {continue;}
      const double distance=inv*edge2.dot(q);
      if (distance>1e-10) {hits.push_back(distance);}
    }
    std::sort(hits.begin(),hits.end());
    std::size_t count=0;double last=-1.;
    for (double distance:hits) {
      if (count==0 || std::abs(distance-last)>1e-8) {++count;last=distance;}
    }
    return count%2==1;
  }
  std::shared_ptr<fcl::BVHModel<fcl::OBBRSSd>> model_;
  std::shared_ptr<fcl::Sphered> probe_;
  double tolerance_;
  bool closed_{false};
  fcl::Vector3d lower_, upper_;
  enum class Cell : uint8_t {Unseen, Near, Far, Boundary};
  double cache_cell_size_{0.};
  fcl::Vector3d cache_origin_;
  std::array<std::size_t, 3> cache_dimensions_{};
  std::shared_ptr<fcl::Sphered> inner_probe_, outer_probe_;
  mutable std::vector<Cell> cache_;
};
}
